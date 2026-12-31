import re
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest

from thesischeck import store
from thesischeck.config import Config

# These statements stay as the code of PR 4 ran them, so they do not come from the modules.
OLD_RUNS = """
CREATE TABLE runs (
    run_id VARCHAR PRIMARY KEY,
    kind VARCHAR NOT NULL,
    thesis_id VARCHAR,
    status VARCHAR NOT NULL,
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    trace_id VARCHAR,
    error VARCHAR
);
"""
OLD_PRICES = """
CREATE TABLE prices (
    ticker VARCHAR NOT NULL,
    "date" DATE NOT NULL,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,
    adj_close DOUBLE NOT NULL,
    volume BIGINT NOT NULL,
    PRIMARY KEY (ticker, "date")
);
"""
OLD_DOCUMENTS = """
CREATE TABLE documents (
    doc_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    doc_type VARCHAR NOT NULL,
    title VARCHAR NOT NULL,
    url VARCHAR,
    period_end DATE,
    known_at DATE NOT NULL,
    private BOOLEAN NOT NULL,
    sha256 VARCHAR NOT NULL UNIQUE,
    chars INTEGER NOT NULL,
    fetched_at TIMESTAMP NOT NULL
);
CREATE INDEX documents_ticker_known_at ON documents (ticker, known_at);
"""
RUN_ROW = """
INSERT INTO runs VALUES
    ('r1', 'demo', NULL, 'done', '2026-12-03 10:00:00', '2026-12-03 10:01:00', 't1', NULL),
    ('r2', 'demo', 'th1', 'failed', '2026-12-04 10:00:00', NULL, NULL, 'boom');
"""
PRICE_ROW = """
INSERT INTO prices VALUES
    ('TEST', '2026-12-03', 1.0, 2.0, 0.5, 1.5, 1.4, 100),
    ('TEST', '2026-12-04', 1.5, 2.5, 1.0, 2.0, 1.9, 200);
"""
JOURNAL = "CREATE TABLE journal (step INTEGER);"
STEPS = ("INSERT INTO journal VALUES (1)", "INSERT INTO journal VALUES (2)")


def write_store(path: Path, *statements: str) -> None:
    with duckdb.connect(str(path)) as con:
        for statement in statements:
            con.execute(statement)


def read(path: Path, sql: str) -> list[tuple[Any, ...]]:
    with duckdb.connect(str(path)) as con:
        return con.execute(sql).fetchall()


def list_tables(path: Path) -> set[str]:
    return {row[0] for row in read(path, "SHOW TABLES")}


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


class TestMigrate:
    @pytest.mark.parametrize(
        "statements",
        [
            (OLD_RUNS, RUN_ROW),
            (OLD_RUNS, OLD_PRICES, PRICE_ROW),
            (OLD_RUNS, OLD_PRICES, OLD_DOCUMENTS, RUN_ROW, PRICE_ROW),
        ],
        ids=["runs", "prices", "runs_prices_and_documents"],
    )
    def test_keeps_all_rows_when_store_has_no_version(
        self, config: Config, tmp_path: Path, statements: tuple[str, ...]
    ):
        path, new_path = config.store_path, tmp_path / "new.duckdb"
        write_store(path, *statements)
        rows = {
            name: read(path, f"SELECT * FROM {name} ORDER BY ALL") for name in list_tables(path)
        }

        store.connect(path).close()
        store.connect(new_path).close()

        assert {name: read(path, f"SELECT * FROM {name} ORDER BY ALL") for name in rows} == rows
        assert list_tables(path) == list_tables(new_path)
        version = read(path, "SELECT version FROM schema_version")
        assert version == read(new_path, "SELECT version FROM schema_version")

    def test_accepts_two_documents_with_one_hash_when_store_had_a_unique_hash(self, config: Config):
        write_store(config.store_path, OLD_RUNS, OLD_PRICES, OLD_DOCUMENTS, PRICE_ROW)
        row = {
            "ticker": "TEST",
            "doc_type": "10-K",
            "title": "Annual report",
            "known_at": "2026-02-20",
            "private": False,
            "sha256": "0" * 64,
            "chars": 10,
            "fetched_at": "2026-02-21 09:30:00",
        }

        con = store.connect(config.store_path)
        for doc_id in ("d1", "d2"):
            store.insert_row(con, "documents", {"doc_id": doc_id, **row})
        con.close()

        stored = read(config.store_path, "SELECT doc_id, sha256 FROM documents ORDER BY doc_id")
        assert stored == [("d1", "0" * 64), ("d2", "0" * 64)]

    def test_new_store_gets_the_last_version_and_runs_no_step(
        self, config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        steps = ("SELECT error('step 1 ran')", "SELECT error('step 2 ran')")
        monkeypatch.setattr(store, "MIGRATIONS", steps, raising=False)

        for _ in range(2):
            store.connect(config.store_path).close()

            assert read(config.store_path, "SELECT version FROM schema_version") == [(2,)]

    @pytest.mark.parametrize(
        ("version", "expected"),
        [(None, [1, 2]), (1, [2]), (2, [])],
        ids=["no_version", "one_step_behind", "last_version"],
    )
    def test_runs_each_missing_step_once_and_in_order(
        self,
        config: Config,
        monkeypatch: pytest.MonkeyPatch,
        version: int | None,
        expected: list[int],
    ):
        monkeypatch.setattr(store, "MIGRATIONS", STEPS, raising=False)
        write_store(config.store_path, OLD_RUNS, JOURNAL)
        if version is not None:
            write_store(
                config.store_path,
                "CREATE TABLE schema_version (version INTEGER NOT NULL)",
                f"INSERT INTO schema_version VALUES ({version})",
            )

        for _ in range(2):
            store.connect(config.store_path).close()

            journal = read(config.store_path, "SELECT step FROM journal ORDER BY rowid")
            assert [step for (step,) in journal] == expected
            assert read(config.store_path, "SELECT version FROM schema_version") == [(2,)]

    def test_failed_step_leaves_tables_rows_and_version_of_the_step_before(
        self, config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        failing = f"CREATE TABLE half (n INTEGER); {STEPS[1]}; SELECT error('no disk')"
        monkeypatch.setattr(store, "MIGRATIONS", (STEPS[0], failing), raising=False)
        write_store(config.store_path, OLD_RUNS, JOURNAL, RUN_ROW)
        runs = read(config.store_path, "SELECT * FROM runs ORDER BY run_id")

        with pytest.raises(duckdb.InvalidInputException, match="no disk"):
            store.connect(config.store_path)

        assert "half" not in list_tables(config.store_path)
        assert read(config.store_path, "SELECT step FROM journal") == [(1,)]
        assert read(config.store_path, "SELECT * FROM runs ORDER BY run_id") == runs
        assert read(config.store_path, "SELECT version FROM schema_version") == [(1,)]

    def test_step_adds_a_column_that_the_module_ddl_indexes(
        self, config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        ddl = """
        CREATE TABLE IF NOT EXISTS slice_rows (slice_row_id VARCHAR, topic VARCHAR);
        CREATE INDEX IF NOT EXISTS slice_rows_topic ON slice_rows (topic);
        """
        step = "ALTER TABLE slice_rows ADD COLUMN topic VARCHAR"
        monkeypatch.setattr(store, "list_table_modules", lambda: (SimpleNamespace(DDL=ddl),))
        monkeypatch.setattr(store, "MIGRATIONS", (step,), raising=False)
        write_store(
            config.store_path,
            OLD_RUNS,
            "CREATE TABLE slice_rows (slice_row_id VARCHAR)",
            "INSERT INTO slice_rows VALUES ('s1')",
        )

        store.connect(config.store_path).close()

        rows = read(config.store_path, "SELECT slice_row_id, topic FROM slice_rows")
        indexes = read(config.store_path, "SELECT index_name FROM duckdb_indexes()")
        assert rows == [("s1", None)]
        assert ("slice_rows_topic",) in indexes

    def test_refuses_store_and_changes_nothing_when_store_is_newer_than_the_code(
        self, newer_store: Path
    ):
        with pytest.raises(store.StoreVersionError) as caught:
            store.connect(newer_store)

        # The temp path of the store can hold any number.
        words = re.findall(r"\w+", str(caught.value).replace(str(newer_store), ""))
        assert {"17", "18"} <= set(words)
        assert list_tables(newer_store) == {"schema_version"}
        assert read(newer_store, "SELECT version FROM schema_version") == [(18,)]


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
