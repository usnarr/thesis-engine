from datetime import UTC, datetime
from types import SimpleNamespace

import duckdb
import pytest

from thesischeck import store
from thesischeck.config import Config


class TestConnect:
    def test_creates_tables_of_each_listed_module_when_store_opens(
        self, config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        module = SimpleNamespace(
            DDL="CREATE TABLE IF NOT EXISTS slice_rows (slice_row_id VARCHAR);"
        )
        monkeypatch.setattr(store, "list_table_modules", lambda: (module,))

        con = store.connect(config.store_path)
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        con.close()

        assert {"runs", "llm_calls", "eval_results", "slice_rows"} <= tables


@pytest.fixture
def reordered(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyConnection:
    """Return a store whose tables hold their columns in reverse order."""
    for table in ("runs", "llm_calls", "eval_results"):
        names = [row[0] for row in con.execute(f"DESCRIBE {table}").fetchall()]
        con.execute(f"CREATE TABLE copied AS SELECT {', '.join(reversed(names))} FROM {table}")
        con.execute(f"DROP TABLE {table}")
        con.execute(f"ALTER TABLE copied RENAME TO {table}")
    return con


@pytest.fixture
def eval_result() -> store.EvalResult:
    return store.EvalResult(
        eval="demo",
        role="parse",
        model="fake/parse",
        prompt_version="1",
        dataset_version="1",
        git_commit="unknown",
        score=1.0,
        n=2,
        metrics={"passed": 2},
        created_at=datetime(2026, 12, 3, tzinfo=UTC),
    )


class TestInsertColumns:
    def test_reads_back_run_when_table_has_another_column_order(self, reordered):
        run = store.Run(
            run_id="r1",
            kind="test",
            status="failed",
            started_at=datetime(2026, 12, 3, tzinfo=UTC),
            trace_id="t1",
            error="boom",
        )

        store.insert_run(reordered, run)

        assert store.get_run(reordered, "r1") == run

    def test_reads_back_llm_call_when_table_has_another_column_order(self, reordered):
        call = store.LlmCall(
            call_id="c1",
            run_id="r1",
            role="parse",
            model="fake/parse",
            prompt_version="1",
            tokens_in=1,
            tokens_out=2,
            tokens_cached=3,
            cost_usd=0.5,
            cache_hit=False,
            duration_ms=4,
            trace_id="t1",
            span_id="s1",
            created_at=datetime(2026, 12, 3, tzinfo=UTC),
        )

        store.insert_llm_call(reordered, call)

        assert store.list_llm_calls(reordered, "r1") == [call]

    def test_reads_back_eval_result_when_table_has_another_column_order(
        self, reordered, eval_result: store.EvalResult
    ):
        store.write_eval(reordered, eval_result)

        assert store.list_eval_results(reordered) == [eval_result]


class TestWriteEval:
    def test_writes_one_row_when_result_is_given(self, con, eval_result: store.EvalResult):
        store.write_eval(con, eval_result)

        assert store.list_eval_results(con) == [eval_result]
