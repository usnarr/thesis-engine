from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from typer.testing import CliRunner

from thesischeck import cli, demo, store
from thesischeck.config import Config
from thesischeck.serve import create_app


class TestRunDemo:
    def test_writes_done_run_with_trace_id_rows_when_run(self, config: Config):
        exporter = InMemorySpanExporter()

        run = demo.run_demo(config, exporter)

        con = store.connect(config.store_path)
        calls = store.list_llm_calls(con, run.run_id)
        con.close()
        names = [span.name for span in exporter.get_finished_spans()]
        assert run.status == "done"
        assert run.trace_id
        assert {call.role for call in calls} == {"parse", "research"}
        assert {call.trace_id for call in calls} == {run.trace_id}
        assert names.count("tool.get_facts") == 1
        assert {"run", "agent.parse", "agent.research"} <= set(names)


class TestPostDemo:
    def test_returns_stored_run_when_posted(self, config: Config):
        exporter = InMemorySpanExporter()
        client = TestClient(create_app(config, exporter))

        response = client.post("/demo")

        body = response.json()
        assert response.status_code == 200
        assert body["status"] == "done"
        assert client.get(f"/runs/{body['run_id']}").status_code == 200
        assert {span.name for span in exporter.get_finished_spans()} >= {"run", "agent.parse"}


class TestDemoCommand:
    @pytest.fixture
    def config_file(self, tmp_path: Path) -> Path:
        roles = "\n".join(f'{role} = "{model}"' for role, model in demo.fake_models())
        path = tmp_path / "tc.toml"
        path.write_text(
            f'store_path = "store.duckdb"\ncache_path = "cache"\n[models]\n{roles}\n',
            encoding="utf-8",
        )
        return path

    def test_exits_1_with_the_api_detail_when_store_is_newer_than_the_code(
        self, config: Config, config_file: Path, newer_store: Path, monkeypatch: pytest.MonkeyPatch
    ):
        app = TestClient(create_app(config, InMemorySpanExporter()))

        def forward(request: httpx.Request) -> httpx.Response:
            answer = app.request(request.method, request.url.path)
            return httpx.Response(answer.status_code, content=answer.content)

        api = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(forward))
        monkeypatch.setattr(cli, "get_client", lambda config: api)

        result = CliRunner().invoke(cli.build_cli(), ["demo", "--config", str(config_file)])

        assert result.exit_code == 1
        [line] = result.output.strip().splitlines()
        assert line.startswith("The store has schema version 18")

    def test_exits_1_naming_the_error_when_the_api_closes_the_connection(
        self, config_file: Path, monkeypatch: pytest.MonkeyPatch
    ):
        def close(request: httpx.Request) -> httpx.Response:
            raise httpx.RemoteProtocolError("")

        api = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(close))
        monkeypatch.setattr(cli, "get_client", lambda config: api)

        result = CliRunner().invoke(cli.build_cli(), ["demo", "--config", str(config_file)])

        assert result.exit_code == 1
        [line] = result.output.strip().splitlines()
        assert line == "The API call failed: RemoteProtocolError"

    @pytest.mark.parametrize("body", [b"<html>", b"", b"\xff", b"[]", b'{"run_id": 1}'])
    def test_exits_1_with_one_line_when_the_api_answer_is_not_a_run(
        self, config_file: Path, monkeypatch: pytest.MonkeyPatch, body: bytes
    ):
        transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
        api = httpx.Client(base_url="http://api.test", transport=transport)
        monkeypatch.setattr(cli, "get_client", lambda config: api)

        result = CliRunner().invoke(cli.build_cli(), ["demo", "--config", str(config_file)])

        assert result.exit_code == 1
        [line] = result.output.strip().splitlines()
        assert line.startswith("The API answer to POST /demo is not a valid Run")
        assert api.is_closed


class TestGetClient:
    @pytest.mark.parametrize("body", [b"<html>", b"[]", b'{"status": "down"}'])
    def test_returns_none_when_another_server_answers(
        self, config: Config, monkeypatch: pytest.MonkeyPatch, body: bytes
    ):
        transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
        other = httpx.Client(base_url="http://api.test", transport=transport)
        monkeypatch.setattr(httpx, "Client", lambda **kwargs: other)

        assert cli.get_client(config) is None
        assert other.is_closed
