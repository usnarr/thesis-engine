import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest
import uvicorn
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from thesischeck import demo, serve, store
from thesischeck.config import Config
from thesischeck.serve import create_app


@pytest.fixture
def client(config: Config) -> TestClient:
    return TestClient(create_app(config))


@pytest.fixture
def demo_run(config: Config) -> store.Run:
    return demo.run_demo(config, InMemorySpanExporter())


@pytest.fixture
def eval_result(config: Config) -> store.EvalResult:
    result = store.EvalResult(
        eval="parse",
        role="parse",
        model="fake/parse",
        prompt_version="1",
        dataset_version="1",
        git_commit="abc123",
        score=0.9,
        n=10,
        metrics={"precision": 0.9},
        created_at=datetime(2026, 12, 3, tzinfo=UTC),
    )
    con = store.connect(config.store_path)
    store.write_eval(con, result)
    con.close()
    return result


class TestHealth:
    def test_returns_status_and_version_when_called(self, client: TestClient):
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok", "version": "0.1.0"}


class TestRuns:
    def test_lists_demo_run_with_cost_when_run_exists(self, client: TestClient, demo_run):
        response = client.get("/runs", params={"limit": 10, "offset": 0})

        body = response.json()
        assert response.status_code == 200
        assert body["total"] == 1
        [item] = body["items"]
        assert item["run_id"] == demo_run.run_id
        assert item["kind"] == "demo"
        assert item["status"] == "done"
        assert item["cost_usd"] > 0
        assert item["tokens_in"] > 0
        assert item["models"] == ["fake/parse", "fake/research"]
        assert set(item) == {
            "run_id",
            "kind",
            "thesis_id",
            "status",
            "started_at",
            "finished_at",
            "cost_usd",
            "tokens_in",
            "tokens_out",
            "models",
        }

    def test_returns_empty_page_when_offset_is_past_the_end(self, client: TestClient, demo_run):
        response = client.get("/runs", params={"offset": 5})

        assert response.json() == {"items": [], "total": 1}

    def test_returns_detail_with_trace_url_and_roles_when_run_exists(
        self, client: TestClient, demo_run, config: Config
    ):
        response = client.get(f"/runs/{demo_run.run_id}")

        body = response.json()
        assert response.status_code == 200
        assert body["trace_url"] == (
            f"{config.phoenix_base_url}/redirects/traces/{demo_run.trace_id}"
        )
        assert body["error"] is None
        assert body["cost_usd"] > 0
        assert [(row["role"], row["calls"]) for row in body["by_role"]] == [
            ("parse", 1),
            ("research", 2),
        ]
        assert set(body["by_role"][0]) == {
            "role",
            "model",
            "prompt_version",
            "calls",
            "tokens_in",
            "tokens_out",
            "tokens_cached",
            "cost_usd",
            "cache_hits",
        }

    def test_returns_404_with_detail_when_run_is_unknown(self, client: TestClient):
        response = client.get("/runs/missing")

        assert response.status_code == 404
        assert response.json() == {"detail": "Run missing not found."}


class TestEvals:
    def test_lists_eval_results_when_rows_exist(self, client: TestClient, eval_result):
        response = client.get("/evals")

        [item] = response.json()["items"]
        assert item["eval"] == "parse"
        assert item["metrics"] == {"precision": 0.9}
        assert item["git_commit"] == "abc123"


class TestCors:
    def test_allows_vite_origin_when_configured(self, client: TestClient):
        response = client.get("/health", headers={"Origin": "http://localhost:5173"})

        assert response.headers["access-control-allow-origin"] == "http://localhost:5173"

    @pytest.mark.parametrize("method", ["GET", "POST", "PATCH", "DELETE"])
    def test_allows_write_methods_when_preflight_comes_from_vite_origin(
        self, client: TestClient, method: str
    ):
        response = client.options(
            "/runs",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": method,
            },
        )

        assert response.status_code == 200
        assert method in response.headers["access-control-allow-methods"]


class TestRouterModules:
    def test_includes_router_of_each_listed_module_when_app_is_built(
        self, config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        router = APIRouter()
        router.add_api_route("/slice", lambda: {"slice": True})
        monkeypatch.setattr(serve, "list_router_modules", lambda: (SimpleNamespace(router=router),))

        response = TestClient(create_app(config)).get("/slice")

        assert response.json() == {"slice": True}


class TestServe:
    def test_answers_parallel_first_requests_when_store_is_new(
        self, config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        tables: list[str] = []
        codes: list[int] = []

        def request_in_parallel(app: FastAPI, **kwargs) -> None:
            with duckdb.connect(str(config.store_path)) as con:
                tables.extend(row[0] for row in con.execute("SHOW TABLES").fetchall())
            client = TestClient(app, raise_server_exceptions=False)
            with ThreadPoolExecutor(8) as pool:
                responses = pool.map(lambda _: client.get("/runs"), range(8))
                codes.extend(response.status_code for response in responses)

        monkeypatch.setattr(uvicorn, "run", request_in_parallel)

        serve.serve(config)

        assert "runs" in tables
        assert codes == [200] * 8


class TestLockedStore:
    def test_names_the_fault_when_store_file_is_corrupt(self, client: TestClient, config: Config):
        config.store_path.write_bytes(b"garbage" * 2000)

        response = client.get("/runs")

        assert response.status_code == 503
        assert "not a valid DuckDB database file" in response.json()["detail"]

    def test_returns_503_with_detail_when_store_is_in_use(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        def refuse(path):
            raise duckdb.IOException("IO Error: Could not set lock on file")

        monkeypatch.setattr(store, "connect", refuse)

        response = client.get("/runs")

        assert response.status_code == 503
        assert response.json()["detail"].startswith("The store is in use by another tc process.")


class TestNewerStore:
    def test_returns_503_with_both_versions_when_store_is_newer_than_the_code(
        self, client: TestClient, newer_store: Path
    ):
        response = client.get("/runs")

        body = response.json()
        assert response.status_code == 503
        assert set(body) == {"detail"}
        # The temp path of the store can hold any number.
        words = re.findall(r"\w+", body["detail"].replace(str(newer_store), ""))
        assert {"17", "18"} <= set(words)
        assert "in use" not in body["detail"]
