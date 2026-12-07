import json
from pathlib import Path

import duckdb
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer, format_span_id, format_trace_id
from pydantic import BaseModel, Field

from thesischeck import llm, store
from thesischeck.config import Config, ConfigError, Limits, Models


class Claims(BaseModel):
    claims: list[str] = Field(min_length=1)


class TickerArgs(BaseModel):
    ticker: str


class Finding(BaseModel):
    status: str
    source: str


@pytest.fixture
def prompt() -> llm.Prompt:
    return llm.Prompt(name="test_parse", version="3", text="Split this reason into claims.")


@pytest.fixture
def tool_log() -> list[str]:
    return []


@pytest.fixture
def tool(tool_log: list[str]) -> llm.Tool:
    def get_facts(args: TickerArgs) -> str:
        tool_log.append(args.ticker)
        return '{"revenue_growth": 0.1}'

    return llm.Tool(name="get_facts", description="Facts.", args=TickerArgs, call=get_facts)


@pytest.fixture
def calls(session: llm.Session, con: duckdb.DuckDBPyConnection):
    def read() -> list[store.LlmCall]:
        return store.list_llm_calls(con, session.run_id or "")

    return read


class TestLoadPrompt:
    def test_reads_version_from_front_matter_when_file_has_one(self, tmp_path: Path):
        (tmp_path / "p.md").write_text("---\nversion: 2\n---\nHello $name.\n", encoding="utf-8")

        prompt = llm.fill_prompt(llm.load_prompt("p", tmp_path), {"name": "NVDA"})

        assert prompt.version == "2"
        assert prompt.text == "Hello NVDA."

    def test_loads_repo_prompts_when_called_by_name(self):
        prompt = llm.load_prompt("demo_parse")

        assert prompt.version == "1"

    def test_raises_when_version_is_missing(self, tmp_path: Path):
        (tmp_path / "p.md").write_text("---\nrole: parse\n---\nHello.\n", encoding="utf-8")

        with pytest.raises(ValueError, match="no version"):
            llm.load_prompt("p", tmp_path)


class TestAsk:
    def test_returns_validated_object_when_reply_matches_schema(self, session, prompt, calls):
        result = llm.ask(session, "parse", prompt, Claims)

        assert result == Claims(claims=["fake"])
        [call] = calls()
        assert call.role == "parse"
        assert call.model == "fake/parse"
        assert call.prompt_version == "3"
        assert call.cache_hit is False
        assert call.cost_usd > 0

    def test_writes_cache_hit_row_with_zero_cost_when_call_repeats(self, session, prompt, calls):
        first = llm.ask(session, "parse", prompt, Claims)

        second = llm.ask(session, "parse", prompt, Claims)

        assert second == first
        miss, hit = calls()
        assert miss.cache_hit is False
        assert hit.cache_hit is True
        assert hit.cost_usd == 0
        assert hit.tokens_in == 0
        assert hit.tokens_out == 0

    def test_misses_cache_when_prompt_text_changes(self, session, prompt, calls):
        llm.ask(session, "parse", prompt, Claims)

        llm.ask(session, "parse", prompt.model_copy(update={"text": "Other."}), Claims)

        assert [call.cache_hit for call in calls()] == [False, False]

    def test_span_ids_match_llm_calls_rows_when_calls_finish(
        self, session, prompt, calls, exporter: InMemorySpanExporter
    ):
        llm.ask(session, "parse", prompt, Claims)
        llm.ask(session, "parse", prompt, Claims)

        contexts = [span.context for span in exporter.get_finished_spans() if span.name == "llm"]
        span_ids = {
            (format_trace_id(context.trace_id), format_span_id(context.span_id))
            for context in contexts
            if context is not None
        }
        rows = calls()
        assert len(span_ids) == 2
        assert len(rows) == 2
        assert {(row.trace_id, row.span_id) for row in rows} == span_ids
        run = store.get_run(session.con, session.run_id)
        assert run is not None
        assert {row.trace_id for row in rows} == {run.trace_id}

    def test_marks_cache_hit_in_span_when_call_repeats(
        self, session, prompt, exporter: InMemorySpanExporter
    ):
        llm.ask(session, "parse", prompt, Claims)
        llm.ask(session, "parse", prompt, Claims)

        llm_spans = [span for span in exporter.get_finished_spans() if span.name == "llm"]
        metadata = [(span.attributes or {})["metadata"] for span in llm_spans]
        assert ['"cache_hit": false' in str(m) for m in metadata] == [True, False]
        assert (llm_spans[1].attributes or {})["llm.cost.total"] == 0


class TestAskRetry:
    @pytest.fixture
    def models(self, models: Models) -> Models:
        return models.model_copy(update={"parse": "fake/bad-once"})

    def test_retries_once_when_first_reply_fails_schema(self, session, prompt, calls):
        result = llm.ask(session, "parse", prompt, Claims)

        assert result == Claims(claims=["fake"])
        assert [call.cache_hit for call in calls()] == [False, False]


class TestAskFailure:
    @pytest.fixture
    def models(self, models: Models) -> Models:
        return models.model_copy(update={"parse": "fake/bad"})

    def test_raises_schema_error_when_retry_also_fails(self, session, prompt, calls):
        with pytest.raises(llm.SchemaError):
            llm.ask(session, "parse", prompt, Claims)

        assert len(calls()) == 2

    def test_caches_nothing_when_reply_fails_schema(self, session, prompt, config: Config):
        with pytest.raises(llm.SchemaError):
            llm.ask(session, "parse", prompt, Claims)

        assert not list(config.cache_path.glob("llm/*/*.json"))


class TestRun:
    def test_returns_result_after_one_tool_call_when_tools_are_given(
        self, session, prompt, tool, tool_log, calls
    ):
        outcome = llm.run(session, "research", prompt, [tool], Finding)

        assert outcome.result == Finding(status="fake", source="fake")
        assert tool_log == ["fake"]
        rows = calls()
        assert [call.role for call in rows] == ["research", "research"]
        assert outcome.steps == 2
        assert outcome.cost_usd == pytest.approx(sum(row.cost_usd for row in rows))
        assert outcome.tokens_in == sum(row.tokens_in for row in rows)
        assert outcome.tokens_out == sum(row.tokens_out for row in rows)

    def test_emits_run_agent_llm_tool_span_tree_when_tool_is_called(
        self, session, prompt, tool, exporter: InMemorySpanExporter
    ):
        llm.run(session, "research", prompt, [tool], Finding)

        spans = {span.name: span for span in exporter.get_finished_spans()}
        agent = spans["agent.research"]
        tool_span = spans["tool.get_facts"]
        attributes = tool_span.attributes or {}
        assert agent.parent is not None
        assert agent.context is not None
        assert tool_span.parent is not None
        assert tool_span.parent.span_id == agent.context.span_id
        assert attributes["openinference.span.kind"] == "TOOL"
        assert attributes["tool.name"] == "get_facts"
        assert (agent.attributes or {})["openinference.span.kind"] == "AGENT"

    def test_raises_budget_error_when_step_cap_is_reached(
        self, config, con, tracer: Tracer, prompt, tool
    ):
        capped = config.model_copy(update={"limits": Limits(max_steps=1)})

        with (
            pytest.raises(llm.BudgetError, match="step cap") as error,
            llm.open_run(capped, con, tracer, kind="test") as session,
        ):
            llm.run(session, "research", prompt, [tool], Finding)

        assert error.value.kind == "steps"

    def test_raises_budget_error_when_cost_cap_is_exceeded(
        self, config, con, tracer: Tracer, prompt, tool
    ):
        capped = config.model_copy(update={"limits": Limits(max_cost_usd=0.0)})

        with (
            pytest.raises(llm.BudgetError, match="over the cap") as error,
            llm.open_run(capped, con, tracer, kind="test") as session,
        ):
            llm.run(session, "research", prompt, [tool], Finding)

        assert error.value.kind == "cost"

    def test_raises_budget_error_when_token_cap_is_exceeded(self, session, prompt, tool):
        capped = session.with_limits(max_tokens=1)

        with pytest.raises(llm.BudgetError, match="tokens") as error:
            llm.run(capped, "research", prompt, [tool], Finding)

        assert error.value.kind == "tokens"


class TestOpenRun:
    def test_marks_run_done_when_body_finishes(self, config, con, tracer: Tracer):
        with llm.open_run(config, con, tracer, kind="test") as session:
            pass

        run = store.get_run(con, session.run_id or "")
        assert run is not None
        assert run.status == "done"
        assert run.finished_at is not None

    def test_marks_run_failed_with_error_when_body_raises(self, config, con, tracer: Tracer):
        with (
            pytest.raises(RuntimeError),
            llm.open_run(config, con, tracer, kind="test") as session,
        ):
            raise RuntimeError("boom")

        run = store.get_run(con, session.run_id or "")
        assert run is not None
        assert run.status == "failed"
        assert run.error == "boom"


class TestEmbed:
    def test_returns_same_vectors_when_texts_repeat(self, session, calls):
        first = llm.embed(session, ["a", "b"])

        second = llm.embed(session, ["a", "b"])

        assert first == second
        assert len(first) == 2
        assert [call.cache_hit for call in calls()] == [False, True]


class TestCheckModels:
    def test_accepts_fake_models_when_all_support_tools(self, config: Config):
        llm.check_models(config)

    @pytest.mark.parametrize("role", ["chat", "research"])
    def test_rejects_model_without_tool_calling_when_role_needs_tools(
        self, config: Config, role: str
    ):
        models = config.models.model_copy(update={role: llm.FAKE_NO_TOOLS})
        broken = config.model_copy(update={"models": models})

        with pytest.raises(ConfigError, match=role):
            llm.check_models(broken)

    def test_accepts_judge_without_tool_calling_when_judge_gets_no_tools(self, config: Config):
        models = config.models.model_copy(update={"judge": llm.FAKE_NO_TOOLS})

        llm.check_models(config.model_copy(update={"models": models}))


def metadata_of(exporter: InMemorySpanExporter, name: str) -> dict:
    [span] = [span for span in exporter.get_finished_spans() if span.name == name]
    return json.loads(str((span.attributes or {})["metadata"]))


class TestStep:
    def test_opens_child_span_without_llm_call_row_when_used(
        self, session, calls, exporter: InMemorySpanExporter
    ):
        with llm.step(session, "verify", claim_id="c1", count=2):
            pass

        [span] = [span for span in exporter.get_finished_spans() if span.name == "verify"]
        assert span.parent is not None
        assert (span.attributes or {})["openinference.span.kind"] == "CHAIN"
        assert metadata_of(exporter, "verify") == {"claim_id": "c1", "count": 2}
        assert calls() == []


class TestSpanAttrs:
    def test_writes_attrs_to_agent_span_metadata_when_ask_gets_attrs(
        self, session, prompt, exporter: InMemorySpanExporter
    ):
        llm.ask(session, "parse", prompt, Claims, attrs={"doc_id": "d1", "page": 3})

        metadata = metadata_of(exporter, "agent.parse")
        assert metadata["doc_id"] == "d1"
        assert metadata["page"] == 3
        assert metadata["role"] == "parse"

    def test_writes_attrs_to_agent_span_metadata_when_run_gets_attrs(
        self, session, prompt, tool, exporter: InMemorySpanExporter
    ):
        llm.run(session, "research", prompt, [tool], Finding, attrs={"task_id": "t1"})

        assert metadata_of(exporter, "agent.research")["task_id"] == "t1"

    def test_writes_attrs_to_embed_span_metadata_when_embed_gets_attrs(
        self, session, exporter: InMemorySpanExporter
    ):
        llm.embed(session, ["a"], attrs={"passage_id": "p1"})

        metadata = metadata_of(exporter, "embed")
        assert metadata["passage_id"] == "p1"
        assert metadata["cache_hit"] is False


class TestIsLocal:
    @pytest.mark.parametrize(
        ("model", "local"),
        [
            ("fake/parse", True),
            ("ollama/llama3.1:8b", True),
            ("ollama_chat/llama3.1:8b", True),
            ("fake/cloud-parse", False),
            ("anthropic/claude-sonnet-4-5", False),
        ],
    )
    def test_reports_whether_model_runs_here_when_role_is_given(
        self, config: Config, model: str, local: bool
    ):
        models = config.models.model_copy(update={"parse": model})

        assert llm.is_local(config.model_copy(update={"models": models}), "parse") is local


class TestPrivacy:
    @pytest.fixture
    def models(self, models: Models) -> Models:
        return models.model_copy(
            update={"parse": "fake/cloud-parse", "research": "fake/cloud-research"}
        )

    @pytest.fixture
    def script(self) -> llm.FakeScript:
        return llm.FakeScript(replies=[llm.Reply(content='{"claims": ["a"]}')])

    @pytest.fixture
    def scripted(self, session, script) -> llm.Session:
        return session.model_copy(update={"script": script})

    def test_allows_call_when_private_is_false(self, scripted, script, prompt):
        llm.ask(scripted, "parse", prompt, Claims)

        assert len(script.calls) == 1

    def test_raises_before_any_call_when_ask_is_private_and_model_is_remote(
        self, scripted, script, prompt, calls
    ):
        with pytest.raises(llm.PrivacyError, match="not local"):
            llm.ask(scripted, "parse", prompt, Claims, private=True)

        assert script.calls == []
        assert calls() == []

    def test_raises_before_any_call_when_run_is_private_and_model_is_remote(
        self, scripted, script, prompt, tool, calls
    ):
        with pytest.raises(llm.PrivacyError):
            llm.run(scripted, "research", prompt, [tool], Finding, private=True)

        assert script.calls == []
        assert calls() == []

    def test_raises_when_embed_is_private_and_model_is_remote(self, config, con, tracer, calls):
        models = config.models.model_copy(update={"embed": "fake/cloud-embed"})
        remote = config.model_copy(update={"models": models})

        with (
            pytest.raises(llm.PrivacyError),
            llm.open_run(remote, con, tracer, kind="test") as session,
        ):
            llm.embed(session, ["a"], private=True)

        assert store.list_llm_calls(con, session.run_id or "") == []

    def test_allows_private_call_when_model_is_local(self, session, prompt):
        result = llm.ask(session, "extract", prompt, Claims, private=True)

        assert result == Claims(claims=["fake"])


class TestFakeScript:
    def test_plays_tool_call_then_result_in_order_when_script_is_given(
        self, session, prompt, tool, tool_log
    ):
        script = llm.FakeScript(
            replies=[
                llm.Reply(
                    content="",
                    tool_calls=[
                        llm.ToolCall(id="c1", name="get_facts", arguments='{"ticker": "NVDA"}')
                    ],
                ),
                llm.Reply(content='{"status": "supported", "source": "10-K"}'),
            ]
        )
        scripted = session.model_copy(update={"script": script})

        outcome = llm.run(scripted, "research", prompt, [tool], Finding)

        assert outcome.result == Finding(status="supported", source="10-K")
        assert tool_log == ["NVDA"]
        assert [call.tools for call in script.calls] == [["get_facts"], ["get_facts"]]
        assert script.calls[1].messages[-1]["role"] == "tool"

    def test_raises_when_script_has_no_reply_left(self, session, prompt):
        scripted = session.model_copy(update={"script": llm.FakeScript(replies=[])})

        with pytest.raises(RuntimeError, match="no reply"):
            llm.ask(scripted, "parse", prompt, Claims)


class TestWithLimits:
    def test_returns_copy_with_new_limits_when_called(self, session):
        capped = session.with_limits(max_steps=2, max_tokens=500)

        assert capped.config.limits == Limits(max_steps=2, max_cost_usd=0.5, max_tokens=500)
        assert session.config.limits == Limits()
        assert capped.run_id == session.run_id


class TestResumeRun:
    def test_joins_stored_trace_and_marks_done_when_run_id_is_given(
        self, config, con, tracer: Tracer, exporter: InMemorySpanExporter
    ):
        with (
            pytest.raises(RuntimeError),
            llm.open_run(config, con, tracer, kind="test") as first,
        ):
            raise RuntimeError("crash")

        with llm.open_run(config, con, tracer, kind="test", run_id=first.run_id) as second:
            llm.embed(second, ["a"])

        run = store.get_run(con, first.run_id or "")
        [call] = store.list_llm_calls(con, first.run_id or "")
        trace_ids = {
            format_trace_id(span.context.trace_id)
            for span in exporter.get_finished_spans()
            if span.context is not None
        }
        assert second.run_id == first.run_id
        assert run is not None
        assert run.status == "done"
        assert run.error is None
        assert trace_ids == {run.trace_id}
        assert call.trace_id == run.trace_id

    def test_raises_when_run_id_is_unknown(self, config, con, tracer: Tracer):
        with (
            pytest.raises(ValueError, match="missing"),
            llm.open_run(config, con, tracer, kind="test", run_id="missing"),
        ):
            pass


class TestPromptLock:
    @pytest.fixture
    def prompts_dir(self, tmp_path: Path) -> Path:
        (tmp_path / "p.md").write_text("---\nversion: 1\n---\nHello.\n", encoding="utf-8")
        assert llm.lock_prompts(tmp_path) == []
        return tmp_path

    def test_passes_when_lock_matches_prompts(self, prompts_dir: Path):
        assert llm.check_prompts(prompts_dir) == []

    def test_passes_repo_prompts_when_lock_is_current(self):
        assert llm.check_prompts() == []

    def test_keeps_old_versions_when_version_is_raised(self, prompts_dir: Path):
        (prompts_dir / "p.md").write_text("---\nversion: 2\n---\nHi.\n", encoding="utf-8")

        problems = llm.check_prompts(prompts_dir)
        llm.lock_prompts(prompts_dir)

        assert problems == ["p version 2 is not in the lock. Run tc lock-prompts."]
        assert set(llm.read_prompt_lock(prompts_dir)["p"]) == {"1", "2"}
        assert llm.check_prompts(prompts_dir) == []

    def test_fails_when_text_changes_and_version_does_not(self, prompts_dir: Path):
        (prompts_dir / "p.md").write_text("---\nversion: 1\n---\nHi.\n", encoding="utf-8")

        assert llm.check_prompts(prompts_dir) == [
            "p text changed but its version is still 1. Raise the version."
        ]

    def test_refuses_to_lock_when_text_changes_and_version_does_not(self, prompts_dir: Path):
        before = (prompts_dir / llm.PROMPT_LOCK).read_text(encoding="utf-8")
        (prompts_dir / "p.md").write_text("---\nversion: 1\n---\nHi.\n", encoding="utf-8")

        problems = llm.lock_prompts(prompts_dir)

        assert len(problems) == 1
        assert (prompts_dir / llm.PROMPT_LOCK).read_text(encoding="utf-8") == before
