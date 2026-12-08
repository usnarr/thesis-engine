import json
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
import uvicorn
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from typer.testing import CliRunner

from thesischeck import cli, llm, serve, store
from thesischeck.config import CONFIG_ENV, Config, load_config

REPO_CONFIG = Path(__file__).resolve().parent.parent / "thesischeck.toml"
ROLES = ("parse", "extract", "research", "write", "chat", "judge", "embed")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


class TestHelp:
    def test_lists_commands_when_help_is_requested(self, runner: CliRunner):
        result = runner.invoke(cli.build_cli(), ["--help"])

        assert result.exit_code == 0
        for command in ("serve", "demo", "eval", "lock-prompts", "openapi", "phoenix"):
            assert command in result.output


class TestOpenapi:
    def test_prints_schema_with_api_paths_when_called(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv(CONFIG_ENV, str(REPO_CONFIG))

        result = runner.invoke(cli.build_cli(), ["openapi"])

        schema = json.loads(result.output)
        assert result.exit_code == 0
        assert set(schema["paths"]) == {
            "/health",
            "/runs",
            "/runs/{run_id}",
            "/evals",
            "/demo",
            "/fact-metrics",
            "/companies/{ticker}",
            "/facts/{ticker}",
            "/facts/{ticker}/{metric}",
            "/fact/{fact_id}",
            "/prices/{ticker}",
            "/macro/{name}",
            "/coverage",
            "/load",
        }


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "tc.toml"
    path.write_text(
        "\n".join(
            [
                'store_path = "store.duckdb"',
                'cache_path = "cache"',
                'otlp_endpoint = "http://127.0.0.1:9/v1/traces"',
                f"api_port = {free_port()}",
                "[models]",
                *(f'{role} = "fake/{role}"' for role in ROLES),
            ]
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def file_config(config_file: Path) -> Config:
    return load_config(config_file)


@pytest.fixture
def memory_spans(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    make = llm.make_tracer_provider
    monkeypatch.setattr(llm, "make_tracer_provider", lambda config, _=None: make(config, exporter))
    return exporter


class TestGetClient:
    def test_returns_client_when_server_answers_on_configured_port(self, file_config: Config):
        server = uvicorn.Server(
            uvicorn.Config(
                serve.create_app(file_config),
                host=file_config.api_host,
                port=file_config.api_port,
                log_level="warning",
            )
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            while not server.started:
                time.sleep(0.01)
            client = cli.get_client(file_config)
        finally:
            server.should_exit = True
            thread.join(timeout=5)

        assert client is not None
        client.close()

    def test_returns_none_when_nothing_listens_on_configured_port(self, file_config: Config):
        assert cli.get_client(file_config) is None


class TestDemoCommand:
    def test_writes_run_through_api_when_server_runs(
        self, runner: CliRunner, config_file: Path, file_config: Config, monkeypatch
    ):
        api = TestClient(serve.create_app(file_config, InMemorySpanExporter()))
        monkeypatch.setattr(cli, "get_client", lambda config: api)

        result = runner.invoke(cli.build_cli(), ["demo", "--config", str(config_file)])

        con = store.connect(file_config.store_path)
        [run] = store.list_run_summaries(con, 10, 0)[0]
        con.close()
        assert result.exit_code == 0, result.output
        assert "via       api" in result.output
        assert f"run_id    {run.run_id}" in result.output
        assert run.status == "done"

    def test_opens_store_file_when_server_does_not_run(
        self, runner: CliRunner, config_file: Path, file_config: Config, memory_spans
    ):
        result = runner.invoke(cli.build_cli(), ["demo", "--config", str(config_file)])

        con = store.connect(file_config.store_path)
        [run] = store.list_run_summaries(con, 10, 0)[0]
        con.close()
        assert result.exit_code == 0, result.output
        assert "via       store" in result.output
        assert run.kind == "demo"


class TestEvalCommand:
    def test_writes_eval_row_when_demo_eval_runs(
        self, runner: CliRunner, config_file: Path, file_config: Config, memory_spans
    ):
        result = runner.invoke(cli.build_cli(), ["eval", "demo", "--config", str(config_file)])

        con = store.connect(file_config.store_path)
        [row] = store.list_eval_results(con)
        con.close()
        assert result.exit_code == 0, result.output
        assert row.eval == "demo"
        assert row.model == "fake/parse"
        assert row.score == 1.0

    def test_writes_one_row_per_model_when_models_are_given(
        self, runner: CliRunner, config_file: Path, file_config: Config, memory_spans
    ):
        args = ["eval", "demo", "--model", "fake/a", "--model", "fake/b"]

        result = runner.invoke(cli.build_cli(), [*args, "--config", str(config_file)])

        con = store.connect(file_config.store_path)
        rows = store.list_eval_results(con)
        con.close()
        assert result.exit_code == 0, result.output
        assert sorted(row.model for row in rows) == ["fake/a", "fake/b"]

    def test_exits_2_when_eval_is_unknown(self, runner: CliRunner, config_file: Path):
        result = runner.invoke(cli.build_cli(), ["eval", "nope", "--config", str(config_file)])

        assert result.exit_code == 2
        assert "No eval named nope" in result.output


class TestLockPrompts:
    def test_exits_0_when_repo_lock_is_current(self, runner: CliRunner):
        result = runner.invoke(cli.build_cli(), ["lock-prompts", "--check"])

        assert result.exit_code == 0, result.output


class TestAppModules:
    def test_adds_typer_app_of_each_listed_module_when_cli_is_built(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ):
        slice_app = typer.Typer(name="slice")
        slice_app.command("hello")(lambda: typer.echo("hello from slice"))
        monkeypatch.setattr(cli, "list_app_modules", lambda: (SimpleNamespace(app=slice_app),))

        result = runner.invoke(cli.build_cli(), ["slice", "hello"])

        assert result.exit_code == 0, result.output
        assert "hello from slice" in result.output
