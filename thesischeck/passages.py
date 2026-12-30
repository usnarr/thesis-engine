import datetime as dt
from collections.abc import Sequence
from typing import TYPE_CHECKING

import duckdb
from pydantic import BaseModel

if TYPE_CHECKING:
    from thesischeck.filings import Document

DDL = """
CREATE TABLE IF NOT EXISTS passages (
    passage_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    doc_id VARCHAR NOT NULL,
    doc_type VARCHAR NOT NULL,
    section VARCHAR NOT NULL,
    seq INTEGER NOT NULL,
    text VARCHAR NOT NULL,
    "offset" INTEGER NOT NULL,
    is_table BOOLEAN NOT NULL,
    known_at DATE NOT NULL,
    private BOOLEAN NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_doc_id_seq ON passages (doc_id, seq);
CREATE INDEX IF NOT EXISTS passages_ticker_known_at ON passages (ticker, known_at);
"""

SECTION_GROUPS: dict[str, tuple[str, ...]] = {
    "mdna": ("item_7", "part1_item2"),
    "risk_factors": ("item_1a", "part2_item1a"),
    "exhibit_99": ("ex_99_1", "ex_99_2"),
}


class Passage(BaseModel):
    passage_id: str  # f"{doc_id}#{seq:05d}"
    ticker: str
    doc_id: str
    doc_type: str
    section: str
    seq: int  # From 0.
    text: str
    offset: int  # In code points of the clean text: clean_text[offset : offset + len(text)] == text
    is_table: bool
    known_at: dt.date
    private: bool


def clean(raw: bytes, media_type: str) -> str:
    """Convert HTML, plain text, Markdown or PDF to NFC text.

    Raise `ValueError` for a PDF without a text layer.
    """
    raise NotImplementedError


def split(document: "Document", text: str, max_chars: int = 1500) -> list[Passage]:
    """Split the clean text of `document` into passages of whole paragraphs.

    A passage stays in one section and does not overlap another. A table is a separate passage.
    A paragraph over `max_chars` splits at a sentence end, and a table at a row end.
    """
    raise NotImplementedError


def get_passages(
    con: duckdb.DuckDBPyConnection, doc_id: str, sections: Sequence[str] | None = None
) -> list[Passage]:
    """Return the passages in `seq` order."""
    raise NotImplementedError


def get_passage(con: duckdb.DuckDBPyConnection, passage_id: str) -> Passage | None:
    raise NotImplementedError
