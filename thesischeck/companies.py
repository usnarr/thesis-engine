import datetime as dt
from datetime import timedelta
from typing import Literal

import duckdb
from pydantic import BaseModel

from thesischeck.fetch import Client

DDL = """
CREATE TABLE IF NOT EXISTS companies (
    ticker VARCHAR PRIMARY KEY,
    cik VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    aliases JSON NOT NULL,
    sic VARCHAR,
    sector VARCHAR,
    fiscal_year_end VARCHAR,
    in_universe BOOLEAN NOT NULL
);
CREATE TABLE IF NOT EXISTS loads (
    source VARCHAR NOT NULL,
    "key" VARCHAR NOT NULL,
    loaded_at TIMESTAMP NOT NULL,
    rows_total INTEGER NOT NULL,
    dropped JSON NOT NULL,
    PRIMARY KEY (source, "key")
);
"""

CoverageStatus = Literal["ok", "fallback", "missing", "not_applicable"]
LoadSource = Literal["facts", "prices", "macro", "companies"]


class NotLoaded(LookupError):
    """The store holds no data for `source` and `key`. The message names the load to run."""

    def __init__(self, source: str, key: str) -> None:
        super().__init__(f"no {source} data for {key}: run the {source} load first")
        self.source = source
        self.key = key


class UnknownMetric(LookupError):
    """The metric name is not in the tag map."""

    def __init__(self, name: str) -> None:
        super().__init__(f"unknown metric: {name}")
        self.name = name


class UnknownTicker(LookupError):
    """The ticker is not in the universe."""

    def __init__(self, ticker: str) -> None:
        super().__init__(f"unknown ticker: {ticker}")
        self.ticker = ticker


class LoadResult(BaseModel):
    source: LoadSource
    key: str
    skipped: bool
    rows_added: int
    rows_total: int
    dropped: dict[str, int]
    latest_known_at: dt.date | None = None
    warnings: list[str] = []


class Coverage(BaseModel):
    ticker: str
    metric: str
    periods_found: int
    first_period_end: dt.date | None = None
    last_period_end: dt.date | None = None
    tag_used: str | None = None
    rank_used: int | None = None
    status: CoverageStatus


class Company(BaseModel):
    ticker: str
    cik: str
    name: str
    aliases: list[str] = []
    sic: str | None = None
    sector: str | None = None
    sector_etf: str | None = None
    fiscal_year_end: str | None = None
    in_universe: bool = True


def load_companies(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    *,
    max_age: timedelta | None = None,
) -> LoadResult:
    """Load the universe file and the SEC company list into `companies`.

    Skip the load when the stored rows are younger than `max_age`.
    """
    raise NotImplementedError


def get_company(con: duckdb.DuckDBPyConnection, ticker: str) -> Company:
    """Return the company for `ticker`. Raise `UnknownTicker` or `NotLoaded`."""
    raise NotImplementedError


def find_company(con: duckdb.DuckDBPyConnection, name: str) -> Company | None:
    """Return the company whose name or alias matches `name`, or None."""
    raise NotImplementedError


def get_universe(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Return the tickers with `in_universe` set, ordered by ticker. Raise `NotLoaded`."""
    raise NotImplementedError


__all__ = [
    "DDL",
    "Company",
    "Coverage",
    "CoverageStatus",
    "LoadResult",
    "LoadSource",
    "NotLoaded",
    "UnknownMetric",
    "UnknownTicker",
    "find_company",
    "get_company",
    "get_universe",
    "load_companies",
]
