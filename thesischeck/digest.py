import datetime as dt
from collections.abc import Sequence
from typing import Literal

import duckdb
from pydantic import BaseModel, Field

from thesischeck import facts, llm
from thesischeck.passages import Passage
from thesischeck.quotes import Scale, Unit
from thesischeck.store import UtcDatetime

NoteKind = Literal[
    "guidance",
    "driver",
    "segment",
    "one_off",
    "risk_new",
    "risk_removed",
    "capital",
    "outlook",
]
Direction = Literal["up", "down", "flat"]
DropReason = Literal[
    "schema_failure",
    "quote_too_short",
    "quote_not_found",
    "number_not_in_quote",
    "scale_mismatch",
    "unit_mismatch",
    "unknown_metric",
    "bad_period",
    "bad_label",
    "kind_mismatch",
    "duplicate",
]

NOTE_METRICS: frozenset[str] = frozenset(metric.name for metric in facts.list_metrics()) | {
    "gross_margin",
    "operating_margin",
    "tax_rate",
}

DDL = """
CREATE TABLE IF NOT EXISTS notes (
    note_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    kind VARCHAR NOT NULL,
    metric VARCHAR,
    direction VARCHAR,
    "value" DOUBLE,
    value_high DOUBLE,
    value_text VARCHAR,
    scale VARCHAR NOT NULL,
    unit VARCHAR NOT NULL,
    fiscal_year INTEGER,
    fiscal_period VARCHAR,
    year_in_quote BOOLEAN NOT NULL,
    label VARCHAR,
    quote VARCHAR NOT NULL,
    quote_start INTEGER NOT NULL,
    quote_end INTEGER NOT NULL,
    passage_id VARCHAR NOT NULL,
    doc_id VARCHAR NOT NULL,
    known_at DATE NOT NULL,
    private BOOLEAN NOT NULL,
    verified BOOLEAN NOT NULL CHECK (verified),
    fact_id VARCHAR,
    fact_value DOUBLE,
    mismatch BOOLEAN NOT NULL,
    superseded BOOLEAN NOT NULL,
    model VARCHAR NOT NULL,
    prompt_version VARCHAR NOT NULL,
    created_at TIMESTAMP NOT NULL
);
CREATE INDEX IF NOT EXISTS notes_ticker_kind_known_at ON notes (ticker, kind, known_at);
CREATE INDEX IF NOT EXISTS notes_passage_id ON notes (passage_id);
CREATE TABLE IF NOT EXISTS note_drops (
    drop_id VARCHAR PRIMARY KEY,
    passage_id VARCHAR NOT NULL,
    doc_id VARCHAR NOT NULL,
    ticker VARCHAR NOT NULL,
    reason VARCHAR NOT NULL,
    draft JSON,
    model VARCHAR NOT NULL,
    prompt_version VARCHAR NOT NULL,
    run_id VARCHAR,
    created_at TIMESTAMP NOT NULL
);
CREATE INDEX IF NOT EXISTS note_drops_ticker_reason ON note_drops (ticker, reason);
CREATE TABLE IF NOT EXISTS extract_log (
    passage_id VARCHAR NOT NULL,
    prompt VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    prompt_version VARCHAR NOT NULL,
    drafts INTEGER NOT NULL,
    kept INTEGER NOT NULL,
    dropped INTEGER NOT NULL,
    run_id VARCHAR,
    created_at TIMESTAMP NOT NULL,
    PRIMARY KEY (passage_id, prompt, model, prompt_version)
);
CREATE TABLE IF NOT EXISTS digest_results (
    run_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    skipped JSON NOT NULL,
    mismatches INTEGER NOT NULL,
    documents INTEGER NOT NULL
);
"""


class NoteDraft(BaseModel):
    kind: NoteKind
    metric: str | None
    direction: Direction | None
    value_text: str | None
    value_high_text: str | None
    scale: Scale
    unit: Unit
    fiscal_year: int | None
    fiscal_period: facts.FiscalPeriod | None
    label: str | None
    quote: str


class NoteDrafts(BaseModel):
    notes: list[NoteDraft] = Field(max_length=5)


class Note(BaseModel):
    note_id: str
    ticker: str
    kind: NoteKind
    metric: str | None
    direction: Direction | None
    value: float | None  # In single units. A percent is a fraction.
    value_high: float | None
    value_text: str | None
    scale: Scale
    unit: Unit
    fiscal_year: int | None
    fiscal_period: facts.FiscalPeriod | None
    year_in_quote: bool
    label: str | None
    quote: str  # Exactly passage.text[quote_start:quote_end], not the text of the draft.
    quote_start: int
    quote_end: int
    passage_id: str
    doc_id: str
    known_at: dt.date
    private: bool
    verified: bool
    fact_id: str | None
    fact_value: float | None
    mismatch: bool
    superseded: bool
    model: str
    prompt_version: str
    created_at: UtcDatetime


class Drop(BaseModel):
    passage_id: str
    reason: DropReason
    draft: NoteDraft | None  # None if the reply does not fit the schema.
    model: str
    prompt_version: str


class DigestResult(BaseModel):
    ticker: str
    run_id: str | None
    documents: int
    passages: int  # Sent to the model.
    skipped: dict[str, int]
    drafts: int
    notes: int
    dropped: int
    drops_by_reason: dict[str, int]
    mismatches: int


def digest(session: llm.Session, ticker: str, doc_ids: Sequence[str] | None = None) -> DigestResult:
    """Extract, verify and store the notes of the stored documents, then compare them with facts.

    Skip a passage that the current model and prompt version already processed.
    """
    raise NotImplementedError


def extract(session: llm.Session, passage: Passage) -> list[NoteDraft]:
    """Return the unverified drafts of one `llm.ask` call. Raise `llm.SchemaError`."""
    raise NotImplementedError


def verify(
    draft: NoteDraft, passage: Passage, model: str, prompt_version: str, min_chars: int = 20
) -> Note | Drop:
    """Check the metric, period, label, quote and numbers. The first failure gives the `Drop`."""
    raise NotImplementedError


def compare_facts(con: duckdb.DuckDBPyConnection, ticker: str) -> int:
    """Set `fact_id`, `fact_value` and `mismatch` on the notes. Return the mismatch count.

    A note without a stored fact for its period stays unlinked. A later call can link it.
    """
    raise NotImplementedError


def get_notes(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    kinds: Sequence[NoteKind] | None = None,
    metric: str | None = None,
    fiscal_year: int | None = None,
    as_of: dt.date | None = None,
    doc_id: str | None = None,
    include_private: bool = False,
    limit: int = 100,
    offset: int = 0,
) -> list[Note]:
    """Return the notes with `known_at <= as_of`, newest first, without superseded notes."""
    raise NotImplementedError


def get_note(con: duckdb.DuckDBPyConnection, note_id: str) -> Note | None:
    """Return the note, also if it is superseded, so that a citation stays valid."""
    raise NotImplementedError


def get_value(note: Note) -> float | None:
    """Return `fact_value` if the note has a `fact_id`, else `value`."""
    raise NotImplementedError


def count_drops(
    con: duckdb.DuckDBPyConnection, ticker: str | None = None, doc_id: str | None = None
) -> dict[str, int]:
    """Return the number of drops per reason."""
    raise NotImplementedError
