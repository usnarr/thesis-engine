import datetime as dt
import importlib
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import duckdb
from pydantic import BaseModel

from thesischeck import fetch, llm, store
from thesischeck.config import Config

MODULES = (
    "quotes",
    "filings",
    "passages",
    "search",
    "digest",
    "risks",
    "api_documents",
    "cli_documents",
)

# The literals are spelled out here, so a changed alias in the package cannot change both sides.
LITERALS: dict[str, Any] = {
    "Scale": Literal["one", "thousand", "million", "billion", "trillion"],
    "Unit": Literal["USD", "USD/shares", "shares", "pct", "bps", "count", "ratio", "none"],
    "QuoteReason": Literal[
        "quote_too_short",
        "quote_not_found",
        "number_not_in_quote",
        "scale_mismatch",
        "unit_mismatch",
    ],
    "NoteKind": Literal[
        "guidance",
        "driver",
        "segment",
        "one_off",
        "risk_new",
        "risk_removed",
        "capital",
        "outlook",
    ],
    "Direction": Literal["up", "down", "flat"],
    "DropReason": Literal[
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
    ],
    "FiscalPeriod": Literal["Q1", "Q2", "Q3", "Q4", "H1", "M9", "FY"],
}

RECORD_NAMES = {
    "filings": ("Document",),
    "passages": ("Passage",),
    "quotes": ("NumberToken", "NumberClaim", "QuoteCheck"),
    "digest": ("NoteDraft", "NoteDrafts", "Note", "Drop", "DigestResult"),
    "search": ("SearchHit",),
    "risks": ("RiskChange",),
}

DAY = dt.date(2026, 2, 20)
MOMENT = dt.datetime(2026, 2, 21, 9, 30, 15, 123456, tzinfo=dt.UTC)

DRAFT: dict[str, Any] = {
    "kind": "guidance",
    "metric": "revenue",
    "direction": "up",
    "value_text": "43.0",
    "value_high_text": "45.0",
    "scale": "billion",
    "unit": "USD",
    "fiscal_year": 2026,
    "fiscal_period": "Q1",
    "label": None,
    "quote": "Revenue was $43.0 billion",
}
NOTE: dict[str, Any] = {
    "note_id": "0123456789abcdef",
    "ticker": "TEST",
    "kind": "guidance",
    "metric": "gross_margin",
    "direction": "up",
    "value": 0.1,
    "value_high": 0.7,
    "value_text": "10",
    "scale": "one",
    "unit": "pct",
    "fiscal_year": 2026,
    "fiscal_period": "Q1",
    "year_in_quote": True,
    "label": "demand",
    "quote": "a margin of 10% in 2026",
    "quote_start": 3,
    "quote_end": 26,
    "passage_id": "0000000001-26-000001#00001",
    "doc_id": "0000000001-26-000001",
    "known_at": DAY,
    "private": True,
    "verified": True,
    "fact_id": "fact-1",
    "fact_value": 0.3,
    "mismatch": True,
    "superseded": True,
    "model": "fake/extract",
    "prompt_version": "1",
    "created_at": MOMENT,
}
NOTE_NULLS = (
    "metric",
    "direction",
    "value",
    "value_high",
    "value_text",
    "fiscal_year",
    "fiscal_period",
    "label",
    "fact_id",
    "fact_value",
)


def load(name: str) -> ModuleType:
    return importlib.import_module(f"thesischeck.{name}")


def get_names() -> dict[str, Any]:
    """Return the names that the expected annotations use."""
    records = {
        record: getattr(load(module), record)
        for module, names in RECORD_NAMES.items()
        for record in names
    }
    return {
        **LITERALS,
        **records,
        "Client": fetch.Client,
        "Con": duckdb.DuckDBPyConnection,
        "Config": Config,
        "Decimal": Decimal,
        "Literal": Literal,
        "Path": Path,
        "Sequence": Sequence,
        "Session": llm.Session,
        "date": dt.date,
        "datetime": dt.datetime,
    }


def to_row(record: BaseModel) -> dict[str, Any]:
    """Return the record as table values, with datetimes in the naive UTC form of the store."""
    return {
        name: store.naive_utc(value) if isinstance(value, dt.datetime) else value
        for name, value in record.model_dump().items()
    }


def list_columns(con: duckdb.DuckDBPyConnection, table: str) -> dict[str, str]:
    """Return the type of each column of `table`."""
    rows = con.execute(
        "SELECT column_name, data_type FROM duckdb_columns() WHERE table_name = ?", [table]
    ).fetchall()
    return dict(rows)
