from datetime import UTC, datetime
from types import SimpleNamespace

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


class TestWriteEval:
    def test_writes_one_row_when_result_is_given(self, con):
        result = store.EvalResult(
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

        store.write_eval(con, result)

        assert store.list_eval_results(con) == [result]
