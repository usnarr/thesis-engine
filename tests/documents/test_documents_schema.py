import json
from typing import Any

import duckdb
import pytest

from thesischeck import store
from thesischeck.config import Config

from .contract import DRAFT, MOMENT, NOTE, NOTE_NULLS, list_columns, load, to_row

PRIMARY_KEYS = {
    "documents": ["doc_id"],
    "passages": ["passage_id"],
    "passage_vectors": ["passage_id", "model"],
    "notes": ["note_id"],
    "note_drops": ["drop_id"],
    "extract_log": ["passage_id", "prompt", "model", "prompt_version"],
}
INDEXES = [
    ("documents", ["ticker", "known_at"]),
    ("passages", ["doc_id", "seq"]),
    ("passages", ["ticker", "known_at"]),
    ("notes", ["ticker", "kind", "known_at"]),
    ("notes", ["passage_id"]),
    ("note_drops", ["ticker", "reason"]),
]
RECORD_TABLES = [
    ("documents", "filings", "Document"),
    ("passages", "passages", "Passage"),
    ("notes", "digest", "Note"),
]
OTHER_COLUMNS = {
    "passage_vectors": {"passage_id", "model", "vector", "created_at"},
    "note_drops": {
        "drop_id",
        "passage_id",
        "doc_id",
        "ticker",
        "reason",
        "draft",
        "model",
        "prompt_version",
        "run_id",
        "created_at",
    },
    "extract_log": {
        "passage_id",
        "prompt",
        "model",
        "prompt_version",
        "drafts",
        "kept",
        "dropped",
        "run_id",
        "created_at",
    },
}
RESULT_COLUMNS = {"run_id", "skipped", "mismatches", "documents"}
STORED_AT = store.naive_utc(MOMENT)


def get_primary_key(con: duckdb.DuckDBPyConnection, table: str) -> list[str]:
    rows = con.execute(
        "SELECT constraint_column_names FROM duckdb_constraints() "
        "WHERE table_name = ? AND constraint_type = 'PRIMARY KEY'",
        [table],
    ).fetchall()
    return rows[0][0] if rows else []


def list_indexes(con: duckdb.DuckDBPyConnection, table: str) -> list[list[str]]:
    rows = con.execute(
        "SELECT expressions FROM duckdb_indexes() WHERE table_name = ?", [table]
    ).fetchall()
    return [
        [name.strip(" \"'") for name in expressions.strip("[]").split(",")]
        for (expressions,) in rows
    ]


def read_rows(con: duckdb.DuckDBPyConnection, table: str) -> list[dict[str, Any]]:
    return store.fetch_dicts(con, f"SELECT * FROM {table}", [])


def find_result_tables(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Return the tables that hold the digest result columns. The table name is open."""
    names = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    return [name for name in names if set(list_columns(con, name)) >= RESULT_COLUMNS]


@pytest.fixture
def note_row() -> dict[str, Any]:
    return to_row(load("digest").Note.model_validate(NOTE))


@pytest.fixture
def drop_row() -> dict[str, Any]:
    return {
        "drop_id": "d1",
        "passage_id": NOTE["passage_id"],
        "doc_id": NOTE["doc_id"],
        "ticker": "TEST",
        "reason": "quote_not_found",
        "draft": None,
        "model": "fake/extract",
        "prompt_version": "1",
        "run_id": "r1",
        "created_at": STORED_AT,
    }


class TestTables:
    @pytest.mark.parametrize(("table", "key"), PRIMARY_KEYS.items(), ids=list(PRIMARY_KEYS))
    def test_table_has_its_primary_key_when_store_is_new(self, con, table: str, key: list[str]):
        assert get_primary_key(con, table) == key

    @pytest.mark.parametrize(
        ("table", "columns"), INDEXES, ids=[f"{t}-{'-'.join(c)}" for t, c in INDEXES]
    )
    def test_table_has_its_index_when_store_is_new(self, con, table: str, columns: list[str]):
        assert columns in list_indexes(con, table)

    @pytest.mark.parametrize(
        ("table", "module", "record"), RECORD_TABLES, ids=[t[0] for t in RECORD_TABLES]
    )
    def test_columns_are_the_record_fields_when_table_stores_a_record(
        self, con, table: str, module: str, record: str
    ):
        assert set(list_columns(con, table)) == set(getattr(load(module), record).model_fields)

    @pytest.mark.parametrize(("table", "columns"), OTHER_COLUMNS.items(), ids=list(OTHER_COLUMNS))
    def test_columns_match_when_table_stores_no_whole_record(
        self, con, table: str, columns: set[str]
    ):
        assert set(list_columns(con, table)) == columns

    def test_one_table_keyed_by_run_holds_the_digest_result_when_store_is_new(self, con):
        [table] = find_result_tables(con)

        assert get_primary_key(con, table) == ["run_id"]

    def test_rows_stay_when_store_opens_a_second_time(self, config: Config, filing, note_row):
        first = store.connect(config.store_path)
        store.insert_row(first, "documents", to_row(filing))
        store.insert_row(first, "notes", note_row)
        first.close()

        second = store.connect(config.store_path)
        documents, notes = read_rows(second, "documents"), read_rows(second, "notes")
        second.close()

        assert documents == [to_row(filing)]
        assert notes == [note_row]


class TestConstraints:
    def test_insert_fails_when_note_is_not_verified(self, con, note_row):
        store.insert_row(con, "notes", note_row)

        with pytest.raises(duckdb.ConstraintException):
            store.insert_row(con, "notes", {**note_row, "note_id": "other", "verified": False})

        assert read_rows(con, "notes") == [note_row]

    def test_insert_keeps_both_documents_when_an_upload_has_the_bytes_of_a_filing(
        self, con, filing
    ):
        row = to_row(filing)
        upload = {**row, "doc_id": "upload-0000000000000000", "private": True}
        store.insert_row(con, "documents", row)
        store.insert_row(con, "documents", upload)

        assert sorted(read_rows(con, "documents"), key=lambda r: r["doc_id"]) == sorted(
            [row, upload], key=lambda r: r["doc_id"]
        )

    def test_insert_fails_when_document_has_a_stored_doc_id(self, con, filing):
        row = to_row(filing)
        store.insert_row(con, "documents", row)

        with pytest.raises(duckdb.ConstraintException):
            store.insert_row(con, "documents", {**row, "sha256": "0" * 64})

        assert read_rows(con, "documents") == [row]


class TestRoundTrip:
    @pytest.mark.parametrize(
        "override",
        [{}, {"url": None, "period_end": None, "private": True, "doc_type": "upload"}],
        ids=["filing", "upload"],
    )
    def test_document_comes_back_equal_when_stored(self, con, filing, override: dict[str, Any]):
        document = type(filing).model_validate({**filing.model_dump(), **override})

        store.insert_row(con, "documents", to_row(document))

        [row] = read_rows(con, "documents")
        assert row == to_row(document)
        assert type(filing).model_validate(row) == document

    def test_passages_come_back_equal_when_stored(self, con, filing_passages):
        for passage in filing_passages:
            store.insert_row(con, "passages", to_row(passage))

        rows = store.fetch_dicts(con, "SELECT * FROM passages ORDER BY seq", [])
        assert rows == [to_row(passage) for passage in filing_passages]
        assert [type(filing_passages[0]).model_validate(row) for row in rows] == filing_passages
        assert rows[-1]["offset"] > 0

    @pytest.mark.parametrize(
        "override", [{}, dict.fromkeys(NOTE_NULLS)], ids=["all_fields", "null_fields"]
    )
    def test_note_comes_back_equal_when_stored(self, con, override: dict[str, Any]):
        record = load("digest").Note
        note = record.model_validate({**NOTE, **override})

        store.insert_row(con, "notes", to_row(note))

        [row] = read_rows(con, "notes")
        assert row == to_row(note)
        assert record.model_validate(row) == note

    @pytest.mark.parametrize("draft", [DRAFT, None], ids=["draft", "no_draft"])
    def test_drop_comes_back_equal_when_stored(self, con, drop_row, draft: dict[str, Any] | None):
        record = load("digest").Drop
        drop = record.model_validate(
            {name: drop_row[name] for name in ("passage_id", "reason", "model", "prompt_version")}
            | {"draft": draft}
        )
        text = None if drop.draft is None else drop.draft.model_dump_json()

        store.insert_row(con, "note_drops", {**drop_row, "draft": text})

        [row] = read_rows(con, "note_drops")
        assert list_columns(con, "note_drops")["draft"] == "JSON"
        assert {**row, "draft": None} == drop_row
        stored = {name: row[name] for name in record.model_fields}
        assert record.model_validate({**stored, "draft": store.parse_json(row["draft"])}) == drop

    def test_vectors_come_back_equal_when_lengths_differ(self, con):
        rows = [
            {"passage_id": "p#00000", "model": model, "vector": vector, "created_at": STORED_AT}
            for model, vector in (("fake/a", [0.5, -1.25, 3.0]), ("fake/b", [0.25, 8.0]))
        ]

        for row in rows:
            store.insert_row(con, "passage_vectors", row)

        stored = store.fetch_dicts(con, "SELECT * FROM passage_vectors ORDER BY model", [])
        assert stored == rows
        assert list_columns(con, "passage_vectors")["vector"] == "FLOAT[]"

    def test_extract_log_row_comes_back_equal_when_stored(self, con):
        row = {
            "passage_id": NOTE["passage_id"],
            "prompt": "extract_note",
            "model": "fake/extract",
            "prompt_version": "1",
            "drafts": 5,
            "kept": 3,
            "dropped": 2,
            "run_id": "r1",
            "created_at": STORED_AT,
        }

        store.insert_row(con, "extract_log", row)

        assert read_rows(con, "extract_log") == [row]

    def test_digest_result_columns_come_back_equal_when_stored(self, con):
        result = load("digest").DigestResult(
            ticker="TEST",
            run_id="r1",
            documents=3,
            passages=7,
            skipped={"table": 2, "risk_10q": 1},
            drafts=5,
            notes=4,
            dropped=1,
            drops_by_reason={"duplicate": 1},
            mismatches=6,
        )
        [table] = find_result_tables(con)
        # The table may hold more of the result than the four columns that the contract fixes.
        values = {
            name: json.dumps(value) if isinstance(value, dict) else value
            for name, value in {**result.model_dump(), "created_at": STORED_AT}.items()
            if name in list_columns(con, table)
        }

        store.insert_row(con, table, values)

        [row] = read_rows(con, table)
        assert row["run_id"] == result.run_id
        assert row["documents"] == result.documents
        assert row["mismatches"] == result.mismatches
        assert store.parse_json(row["skipped"]) == result.skipped
