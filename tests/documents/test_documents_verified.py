import duckdb
import pytest

from thesischeck import store
from thesischeck.digest import Note

from .contract import NOTE, to_row


def test_insert_fails_when_verified_is_null(con: duckdb.DuckDBPyConnection):
    row = to_row(Note.model_validate(NOTE))

    with pytest.raises(duckdb.ConstraintException, match="verified"):
        store.insert_row(con, "notes", {**row, "verified": None})
