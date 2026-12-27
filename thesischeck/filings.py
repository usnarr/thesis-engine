import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import duckdb
from pydantic import BaseModel

from thesischeck.config import Config
from thesischeck.fetch import Client
from thesischeck.store import UtcDatetime

DDL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    doc_type VARCHAR NOT NULL,
    title VARCHAR NOT NULL,
    url VARCHAR,
    period_end DATE,
    known_at DATE NOT NULL,
    private BOOLEAN NOT NULL,
    sha256 VARCHAR NOT NULL,
    chars INTEGER NOT NULL,
    fetched_at TIMESTAMP NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_ticker_known_at ON documents (ticker, known_at);
"""


class Document(BaseModel):
    doc_id: str  # The EDGAR accession number, or "upload-" and 16 hex digits of `sha256`.
    ticker: str
    doc_type: str
    title: str
    url: str | None
    period_end: dt.date | None
    known_at: dt.date
    private: bool
    sha256: str  # Of the raw bytes, not of the clean text.
    chars: int  # Of the clean text.
    fetched_at: UtcDatetime


def fetch(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    ticker: str,
    forms: Sequence[str] = ("10-K", "10-Q", "8-K"),
    limit: int = 2,
    since: dt.date | None = None,
) -> list[Document]:
    """Store the newest `limit` filings of each form, with their passages.

    An 8-K includes its EX-99 exhibits. A stored filing is not loaded again.
    """
    raise NotImplementedError


def add_document(
    con: duckdb.DuckDBPyConnection,
    cfg: Config,
    path: Path,
    ticker: str,
    title: str | None = None,
    known_at: dt.date | None = None,
    private: bool = True,
) -> Document:
    """Store an uploaded file with its passages.

    Return the stored upload when an upload with the same bytes exists.
    A filing with the same bytes does not count.
    `known_at` defaults to the upload date.
    """
    raise NotImplementedError


def get_documents(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    doc_types: Sequence[str] | None = None,
    since: dt.date | None = None,
    until: dt.date | None = None,
    include_private: bool = False,
) -> list[Document]:
    """Return the newest document first. `since` and `until` limit `known_at`."""
    raise NotImplementedError


def get_document(con: duckdb.DuckDBPyConnection, doc_id: str) -> Document | None:
    raise NotImplementedError


def delete_document(con: duckdb.DuckDBPyConnection, cfg: Config, doc_id: str) -> None:
    """Remove an upload, its raw file, passages, vectors, notes, drops and `extract_log` rows.

    Raise `ValueError` for an EDGAR document.
    """
    raise NotImplementedError
