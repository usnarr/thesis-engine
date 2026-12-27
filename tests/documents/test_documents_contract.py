from typing import get_type_hints

import duckdb
import pytest

from .contract import get_names, list_columns, load
from .test_documents_signatures import get_function, make_function, read_hints, read_parameters

TABLES = {
    "documents": {
        "doc_id": "VARCHAR NOT NULL",
        "ticker": "VARCHAR NOT NULL",
        "doc_type": "VARCHAR NOT NULL",
        "title": "VARCHAR NOT NULL",
        "url": "VARCHAR",
        "period_end": "DATE",
        "known_at": "DATE NOT NULL",
        "private": "BOOLEAN NOT NULL",
        "sha256": "VARCHAR NOT NULL",
        "chars": "INTEGER NOT NULL",
        "fetched_at": "TIMESTAMP NOT NULL",
    },
    "passages": {
        "passage_id": "VARCHAR NOT NULL",
        "ticker": "VARCHAR NOT NULL",
        "doc_id": "VARCHAR NOT NULL",
        "doc_type": "VARCHAR NOT NULL",
        "section": "VARCHAR NOT NULL",
        "seq": "INTEGER NOT NULL",
        "text": "VARCHAR NOT NULL",
        "offset": "INTEGER NOT NULL",
        "is_table": "BOOLEAN NOT NULL",
        "known_at": "DATE NOT NULL",
        "private": "BOOLEAN NOT NULL",
    },
    "passage_vectors": {
        "passage_id": "VARCHAR NOT NULL",
        "model": "VARCHAR NOT NULL",
        "vector": "FLOAT[] NOT NULL",
        "created_at": "TIMESTAMP NOT NULL",
    },
    "notes": {
        "note_id": "VARCHAR NOT NULL",
        "ticker": "VARCHAR NOT NULL",
        "kind": "VARCHAR NOT NULL",
        "metric": "VARCHAR",
        "direction": "VARCHAR",
        "value": "DOUBLE",
        "value_high": "DOUBLE",
        "value_text": "VARCHAR",
        "scale": "VARCHAR NOT NULL",
        "unit": "VARCHAR NOT NULL",
        "fiscal_year": "INTEGER",
        "fiscal_period": "VARCHAR",
        "year_in_quote": "BOOLEAN NOT NULL",
        "label": "VARCHAR",
        "quote": "VARCHAR NOT NULL",
        "quote_start": "INTEGER NOT NULL",
        "quote_end": "INTEGER NOT NULL",
        "passage_id": "VARCHAR NOT NULL",
        "doc_id": "VARCHAR NOT NULL",
        "known_at": "DATE NOT NULL",
        "private": "BOOLEAN NOT NULL",
        "verified": "BOOLEAN NOT NULL",
        "fact_id": "VARCHAR",
        "fact_value": "DOUBLE",
        "mismatch": "BOOLEAN NOT NULL",
        "superseded": "BOOLEAN NOT NULL",
        "model": "VARCHAR NOT NULL",
        "prompt_version": "VARCHAR NOT NULL",
        "created_at": "TIMESTAMP NOT NULL",
    },
    "note_drops": {
        "drop_id": "VARCHAR NOT NULL",
        "passage_id": "VARCHAR NOT NULL",
        "doc_id": "VARCHAR NOT NULL",
        "ticker": "VARCHAR NOT NULL",
        "reason": "VARCHAR NOT NULL",
        "draft": "JSON",
        "model": "VARCHAR NOT NULL",
        "prompt_version": "VARCHAR NOT NULL",
        "run_id": "VARCHAR",
        "created_at": "TIMESTAMP NOT NULL",
    },
    "extract_log": {
        "passage_id": "VARCHAR NOT NULL",
        "prompt": "VARCHAR NOT NULL",
        "model": "VARCHAR NOT NULL",
        "prompt_version": "VARCHAR NOT NULL",
        "drafts": "INTEGER NOT NULL",
        "kept": "INTEGER NOT NULL",
        "dropped": "INTEGER NOT NULL",
        "run_id": "VARCHAR",
        "created_at": "TIMESTAMP NOT NULL",
    },
    "digest_results": {
        "run_id": "VARCHAR NOT NULL",
        "ticker": "VARCHAR NOT NULL",
        "skipped": "JSON NOT NULL",
        "mismatches": "INTEGER NOT NULL",
        "documents": "INTEGER NOT NULL",
    },
}
# A reader computes these from the `extract_log` and `note_drops` rows of the run.
DERIVED_RESULT_FIELDS = {"passages", "drafts", "notes", "dropped", "drops_by_reason"}
FIND_TEXT = (
    "(con: Con, query: str, ticker: str | None = None, "
    "doc_types: Sequence[str] | None = None, sections: Sequence[str] | None = None, "
    "as_of: date | None = None, limit: int = 10, "
    "include_private: bool = False) -> list[SearchHit]"
)


@pytest.mark.parametrize(("table", "columns"), TABLES.items(), ids=list(TABLES))
def test_column_types_and_nulls_match_the_contract_when_store_is_new(
    con: duckdb.DuckDBPyConnection, table: str, columns: dict[str, str]
):
    rows = con.execute(
        "SELECT column_name, data_type, is_nullable FROM duckdb_columns() WHERE table_name = ?",
        [table],
    ).fetchall()

    stored = {name: kind if nullable else f"{kind} NOT NULL" for name, kind, nullable in rows}
    assert stored == columns


def test_digest_result_fields_are_stored_when_no_other_table_gives_them(
    con: duckdb.DuckDBPyConnection,
):
    fields = set(load("digest").DigestResult.model_fields)

    assert fields - set(list_columns(con, "digest_results")) == DERIVED_RESULT_FIELDS


def test_text_search_signature_matches_the_contract_when_inspected():
    names = get_names()
    func, expected = get_function("search.find_text"), make_function(FIND_TEXT, names)

    assert read_parameters(func) == read_parameters(expected)
    assert read_hints(func, names) == get_type_hints(expected)
