import hashlib
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest

from thesischeck import store
from thesischeck.config import Config

FIXTURES = Path(__file__).parent / "fixtures"
CORE_TABLES = {"runs", "llm_calls", "eval_results"}
STEPS_ABOVE_INTEGER_MAX = range(2**31)
# A new step n needs its SHA-256 at the end of this list and `fixtures/store_version_<n>.sql`. Make
# that file from a store that the code with step n created: its version row and the `sql` column of
# `duckdb_tables()` and `duckdb_indexes()`. Never change an old hash or an old file.
STEP_HASHES = ["a9446cc37ca2887ac8a913a55067b064d2d15b0ced2acb87760cf3192c871a75"]
STEPS = ("INSERT INTO journal VALUES (1)", "INSERT INTO journal VALUES (2)")
# Columns come in name order, because a step can only add a column at the end of a table.
SCHEMA_SQL = (
    "SELECT table_name, column_name, data_type, is_nullable, column_default "
    "FROM duckdb_columns() WHERE NOT internal ORDER BY ALL",
    "SELECT table_name, constraint_text FROM duckdb_constraints() ORDER BY ALL",
    "SELECT table_name, index_name, sql FROM duckdb_indexes() ORDER BY ALL",
)
HOLD_STORE = """
import sys, duckdb
con = duckdb.connect(sys.argv[1])
print("open", flush=True)
sys.stdin.read()
con.close()
"""


def write_released_store(path: Path, version: int) -> None:
    """Write a store with the tables that the first code of this schema version made."""
    fixture = FIXTURES / f"store_version_{version}.sql"
    assert fixture.exists(), f"Add {fixture.name}. The comment at STEP_HASHES says how to make it."
    with duckdb.connect(str(path)) as con:
        con.execute(fixture.read_text(encoding="utf-8"))


def read_tables(path: Path) -> set[str]:
    with duckdb.connect(str(path)) as con:
        return {name for (name,) in con.execute("SHOW TABLES").fetchall()}


def read_schema(path: Path) -> list[list[tuple]]:
    with duckdb.connect(str(path)) as con:
        return [con.execute(sql).fetchall() for sql in SCHEMA_SQL]


def read_journal(path: Path) -> list[int]:
    with duckdb.connect(str(path)) as con:
        return [
            step for (step,) in con.execute("SELECT step FROM journal ORDER BY rowid").fetchall()
        ]


@pytest.fixture
def old_store(config: Config, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write a store of version 0 with an empty journal, for code that knows `STEPS`."""
    monkeypatch.setattr(store, "MIGRATIONS", STEPS)
    with duckdb.connect(str(config.store_path)) as con:
        con.execute("CREATE TABLE journal (step INTEGER)")
        con.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
        con.execute("INSERT INTO schema_version VALUES (0)")
    return config.store_path


class TestSchema:
    def test_each_released_step_keeps_its_text(self):
        hashes = [hashlib.sha256(step.encode()).hexdigest() for step in store.MIGRATIONS]

        assert hashes == STEP_HASHES, (
            "Add the hash of a new step to the end of STEP_HASHES. Never change a released step."
        )

    @pytest.mark.parametrize("version", range(len(store.MIGRATIONS) + 1))
    def test_released_store_gets_the_schema_of_a_new_store(
        self, config: Config, tmp_path: Path, version: int
    ):
        new_path = tmp_path / "new.duckdb"
        write_released_store(config.store_path, version)

        store.connect(config.store_path).close()
        store.connect(new_path).close()

        assert read_schema(config.store_path) == read_schema(new_path)

    def test_every_step_runs_when_store_has_only_the_core_tables(
        self, config: Config, tmp_path: Path
    ):
        new_path = tmp_path / "new.duckdb"
        write_released_store(config.store_path, 0)
        with duckdb.connect(str(config.store_path)) as con:
            for (name,) in con.execute("SHOW TABLES").fetchall():
                if name not in CORE_TABLES:
                    con.execute(f"DROP TABLE {name}")
        assert read_tables(config.store_path) == CORE_TABLES

        store.connect(config.store_path).close()
        store.connect(new_path).close()

        assert read_schema(config.store_path) == read_schema(new_path)

    def test_refuses_to_drop_documents_that_have_rows(self, config: Config):
        with duckdb.connect(str(config.store_path)) as con:
            con.execute("CREATE TABLE documents (doc_id VARCHAR)")
            con.execute("INSERT INTO documents VALUES ('d1')")

        with pytest.raises(
            duckdb.InvalidInputException, match=r"documents because it holds 1 .*try again"
        ):
            store.connect(config.store_path)

        with duckdb.connect(str(config.store_path)) as con:
            assert con.execute("SELECT * FROM documents").fetchall() == [("d1",)]


class TestVersion:
    def test_leaves_no_version_table_when_its_first_row_fails(
        self, config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        with monkeypatch.context() as patch:
            patch.setattr(store, "MIGRATIONS", STEPS_ABOVE_INTEGER_MAX)
            with pytest.raises(duckdb.ConversionException):
                store.connect(config.store_path)

        assert read_tables(config.store_path) == set()
        with store.connect(config.store_path) as con:
            [version] = con.execute("SELECT version FROM schema_version").fetchall()
        assert version == (len(store.MIGRATIONS),)

    @pytest.mark.parametrize("version", [-1, None])
    def test_refuses_a_version_that_is_not_a_step_count(
        self, con: duckdb.DuckDBPyConnection, version: int | None
    ):
        with pytest.raises(duckdb.ConstraintException):
            con.execute("UPDATE schema_version SET version = ?", [version])

    @pytest.mark.parametrize(("versions", "count"), [([], 0), ([0, 1], 2)])
    def test_names_the_row_count_when_store_has_not_one_version(
        self, old_store: Path, versions: list[int], count: int
    ):
        with duckdb.connect(str(old_store)) as con:
            con.execute("DELETE FROM schema_version")
            for version in versions:
                con.execute("INSERT INTO schema_version VALUES (?)", [version])

        with pytest.raises(store.StoreVersionError, match=f"schema_version has {count} rows"):
            store.connect(old_store)

        assert read_journal(old_store) == []

    @pytest.mark.parametrize("version", [-1, -9, None])
    def test_names_the_version_when_a_table_without_check_holds_no_step_count(
        self, old_store: Path, version: int | None
    ):
        with duckdb.connect(str(old_store)) as con:
            con.execute("ALTER TABLE schema_version ALTER version DROP NOT NULL")
            con.execute("UPDATE schema_version SET version = ?", [version])

        with pytest.raises(
            store.StoreVersionError, match=rf"schema_version holds {version} .*, so replace"
        ):
            store.connect(old_store)

        assert read_journal(old_store) == []


class TestClose:
    @pytest.mark.parametrize(
        ("steps", "ddl", "error"),
        [
            (("SELECT error('no disk')", "SELECT 1"), "", duckdb.InvalidInputException),
            ((), "", store.StoreVersionError),
            (("SELECT 1",), "SELECT error('no disk')", duckdb.InvalidInputException),
        ],
        ids=["failed_step", "newer_store", "failed_ddl"],
    )
    def test_closes_the_file_when_open_fails(
        self,
        config: Config,
        monkeypatch: pytest.MonkeyPatch,
        steps: tuple[str, ...],
        ddl: str,
        error: type[Exception],
    ):
        monkeypatch.setattr(store, "MIGRATIONS", steps)
        monkeypatch.setattr(store, "list_table_modules", lambda: (SimpleNamespace(DDL=ddl),))
        with duckdb.connect(str(config.store_path)) as con:
            con.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
            con.execute(f"INSERT INTO schema_version VALUES ({1 if not steps else 0})")

        # `caught` keeps the traceback, and so the connection, alive.
        with pytest.raises(error) as caught:
            store.connect(config.store_path)

        # DuckDB refuses a read-only open while a writer is open in this process.
        duckdb.connect(str(config.store_path), read_only=True).close()
        assert caught.value


class TestTwoWriters:
    def test_runs_each_step_once_when_another_connection_runs_steps_in_between(
        self, old_store: Path, monkeypatch: pytest.MonkeyPatch
    ):
        transaction = store.transaction

        @contextmanager
        def run_a_step_elsewhere_first(con: duckdb.DuckDBPyConnection) -> Iterator[None]:
            with monkeypatch.context() as patch, duckdb.connect(str(old_store)) as other:
                patch.setattr(store, "transaction", transaction)
                store.run_next_step(other)
            with transaction(con):
                yield

        monkeypatch.setattr(store, "transaction", run_a_step_elsewhere_first)

        store.connect(old_store).close()

        assert read_journal(old_store) == [1, 2]

    def test_leaves_the_step_to_the_other_connection_when_both_run_it(self, old_store: Path):
        with duckdb.connect(str(old_store)) as other:
            other.begin()
            other.execute("INSERT INTO journal VALUES (1)")
            other.execute("UPDATE schema_version SET version = 1")
            with pytest.raises(duckdb.TransactionException):
                store.connect(old_store)
            other.commit()

        store.connect(old_store).close()

        assert read_journal(old_store) == [1, 2]

    def test_raises_io_error_until_the_other_process_closes_the_store(self, old_store: Path):
        with subprocess.Popen(
            [sys.executable, "-c", HOLD_STORE, str(old_store)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as holder:
            assert holder.stdout is not None
            assert holder.stdout.readline().strip() == "open"
            with pytest.raises(duckdb.IOException):
                store.connect(old_store)
            holder.communicate()

        store.connect(old_store).close()

        assert read_journal(old_store) == [1, 2]
