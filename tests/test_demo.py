from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from thesischeck import demo, store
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
