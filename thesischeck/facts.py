import datetime as dt
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel, computed_field

from thesischeck.companies import Company as Company
from thesischeck.companies import Coverage as Coverage
from thesischeck.companies import LoadResult as LoadResult
from thesischeck.companies import NotLoaded as NotLoaded
from thesischeck.companies import UnknownMetric as UnknownMetric
from thesischeck.companies import UnknownTicker as UnknownTicker
from thesischeck.companies import find_company as find_company
from thesischeck.companies import get_company as get_company
from thesischeck.companies import get_universe as get_universe
from thesischeck.companies import load_companies as load_companies
from thesischeck.fetch import Client

FiscalPeriod = Literal["Q1", "Q2", "Q3", "Q4", "H1", "M9", "FY"]
Unit = Literal["USD", "shares", "USD/shares"]
Freq = Literal["quarter", "annual", "ttm"]
Statement = Literal["income", "cash_flow", "balance", "other"]
Kind = Literal["flow", "stock", "per_share", "average", "cover"]
PeriodKind = Literal["Q", "FY", "TTM", "point"]

DDL = """
CREATE TABLE IF NOT EXISTS facts (
    fact_id VARCHAR PRIMARY KEY,
    cik VARCHAR NOT NULL,
    metric VARCHAR NOT NULL,
    tag VARCHAR NOT NULL,
    entry_rank INTEGER NOT NULL,
    "value" DOUBLE NOT NULL,
    unit VARCHAR NOT NULL,
    period_start DATE,
    period_end DATE NOT NULL,
    fiscal_year INTEGER,
    fiscal_period VARCHAR,
    form VARCHAR NOT NULL,
    known_at DATE NOT NULL,
    accession VARCHAR NOT NULL
);
"""


class Fact(BaseModel):
    fact_id: str
    ticker: str
    metric: str
    value: float
    unit: Unit
    period_start: dt.date | None
    period_end: dt.date
    fiscal_year: int | None
    fiscal_period: FiscalPeriod | None
    form: str
    known_at: dt.date
    accession: str
    tag: str

    @computed_field
    @property
    def fiscal_label(self) -> str | None:
        if self.fiscal_year is None or self.fiscal_period is None:
            return None
        if self.fiscal_period == "FY":
            return f"FY{self.fiscal_year}"
        return f"FY{self.fiscal_year}{self.fiscal_period}"


class Value(BaseModel):
    ticker: str
    metric: str
    value: float | None
    unit: Unit
    period: PeriodKind
    period_start: dt.date | None = None
    period_end: dt.date
    fiscal_year: int | None = None
    fiscal_period: FiscalPeriod | None = None
    fiscal_label: str | None = None
    known_at: dt.date | None = None
    formula_id: str
    ids: list[str] = []
    warnings: list[str] = []


class MetricDef(BaseModel):
    name: str
    label: str
    statement: Statement
    kind: Kind
    unit: Unit


class Period(BaseModel):
    fiscal_year: int
    fiscal_period: FiscalPeriod
    period_end: dt.date
    label: str


class Line(BaseModel):
    metric: str
    label: str
    unit: Unit
    cells: list[Value]


class Statements(BaseModel):
    ticker: str
    freq: Freq
    as_of: dt.date | None = None
    periods: list[Period]
    income: list[Line]
    cash_flow: list[Line]
    balance: list[Line]
    other: list[Line]


def load(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    tickers: Sequence[str],
    *,
    bulk: Path | None = None,
    max_age: timedelta | None = None,
) -> list[LoadResult]:
    """Fetch the filings for `tickers` and store the mapped facts, one result per ticker.

    Read the company-facts documents from the `bulk` archive when it is set.
    Skip a ticker whose stored facts are younger than `max_age`.
    """
    raise NotImplementedError


def list_metrics() -> list[MetricDef]:
    """Return the definition of every mapped metric."""
    raise NotImplementedError


def get_facts(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    metrics: Sequence[str] | None = None,
    *,
    as_of: dt.date | None = None,
    start: dt.date | None = None,
    end: dt.date | None = None,
    vintages: bool = False,
) -> list[Fact]:
    """Return the stored facts, ordered by period end.

    Return only facts with `known_at <= as_of` when `as_of` is set.
    Return every vintage of a period when `vintages` is set, else the latest one.
    Raise `UnknownTicker`, `UnknownMetric` or `NotLoaded`.
    """
    raise NotImplementedError


def get_fact(con: duckdb.DuckDBPyConnection, fact_id: str) -> Fact | None:
    """Return the fact stored under `fact_id`, or None."""
    raise NotImplementedError


def as_of(facts: list[Fact], day: dt.date) -> list[Fact]:
    """Return the facts with `known_at <= day`, keeping the latest vintage of each period."""
    raise NotImplementedError


def get_quarters(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    metrics: Sequence[str] | None = None,
    *,
    as_of: dt.date | None = None,
    n: int | None = None,
) -> dict[str, list[Value]]:
    """Return the quarterly values per metric, oldest first, limited to the last `n`."""
    raise NotImplementedError


def get_series(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    metric: str,
    *,
    freq: Freq = "quarter",
    as_of: dt.date | None = None,
    n: int | None = None,
) -> list[Value]:
    """Return the values of one metric at `freq`, oldest first, limited to the last `n`."""
    raise NotImplementedError


def ttm(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    metric: str,
    *,
    as_of: dt.date | None = None,
) -> Value:
    """Return the trailing twelve months of a flow metric, or the latest value of a stock metric."""
    raise NotImplementedError


def get_statements(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    *,
    freq: Freq = "quarter",
    as_of: dt.date | None = None,
    n: int = 5,
) -> Statements:
    """Return the four statement groups as aligned lines over the last `n` periods."""
    raise NotImplementedError


def get_coverage(
    con: duckdb.DuckDBPyConnection, tickers: Sequence[str] | None = None
) -> list[Coverage]:
    """Return one `Coverage` per ticker and metric. Cover the universe when `tickers` is None."""
    raise NotImplementedError
