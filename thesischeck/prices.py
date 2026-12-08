import datetime as dt

import duckdb
import pandas as pd
from pydantic import BaseModel, computed_field

from thesischeck.companies import LoadResult
from thesischeck.fetch import Client

DDL = """
CREATE TABLE IF NOT EXISTS prices (
    ticker VARCHAR NOT NULL,
    "date" DATE NOT NULL,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,
    adj_close DOUBLE NOT NULL,
    volume BIGINT NOT NULL,
    PRIMARY KEY (ticker, "date")
);
CREATE TABLE IF NOT EXISTS splits (
    ticker VARCHAR NOT NULL,
    "date" DATE NOT NULL,
    ratio DOUBLE NOT NULL,
    PRIMARY KEY (ticker, "date")
);
"""


class PriceBar(BaseModel):
    ticker: str
    date: dt.date
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: int

    @computed_field
    @property
    def bar_id(self) -> str:
        return f"price:{self.ticker}:{self.date.isoformat()}"


class Split(BaseModel):
    ticker: str
    date: dt.date
    ratio: float


def load(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    tickers: list[str],
    *,
    start: dt.date | None = None,
    max_age: dt.timedelta | None = None,
) -> list[LoadResult]:
    """Fetch daily bars and splits for each ticker and store them.

    Return one `LoadResult` per ticker. A ticker with data fresher than `max_age` is skipped.
    """
    raise NotImplementedError


def get_prices(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    *,
    start: dt.date | None = None,
    end: dt.date | None = None,
    as_of: dt.date | None = None,
) -> pd.DataFrame:
    """Return the stored daily bars in date order, with one column per `PriceBar` field.

    Raise `NotLoaded` if the store has none.
    """
    raise NotImplementedError


def get_price(
    con: duckdb.DuckDBPyConnection, ticker: str, *, as_of: dt.date | None = None
) -> PriceBar:
    """Return the last bar on or before `as_of`, or the latest bar if `as_of` is None.

    Raise `NotLoaded` if none exists.
    """
    raise NotImplementedError


def get_splits(con: duckdb.DuckDBPyConnection, ticker: str) -> list[Split]:
    """Return the stored splits in date order."""
    raise NotImplementedError
