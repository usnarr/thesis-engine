import datetime as dt

import duckdb
import pandas as pd
from pydantic import BaseModel, computed_field

from thesischeck.companies import LoadResult
from thesischeck.fetch import Client

DDL = """
CREATE TABLE IF NOT EXISTS macro (
    name VARCHAR NOT NULL,
    series_id VARCHAR NOT NULL,
    "date" DATE NOT NULL,
    "value" DOUBLE NOT NULL,
    known_at DATE NOT NULL,
    PRIMARY KEY (name, "date")
);
"""


class MacroPoint(BaseModel):
    name: str
    date: dt.date
    value: float
    known_at: dt.date

    @computed_field
    @property
    def point_id(self) -> str:
        return f"macro:{self.name}:{self.date.isoformat()}"


def load(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    names: list[str] | None = None,
    *,
    max_age: dt.timedelta | None = None,
) -> list[LoadResult]:
    """Fetch the named series, or every configured series if `names` is None, and store them.

    Return one `LoadResult` per series.
    """
    raise NotImplementedError


def get_series(
    con: duckdb.DuckDBPyConnection,
    name: str,
    *,
    start: dt.date | None = None,
    end: dt.date | None = None,
    as_of: dt.date | None = None,
) -> pd.DataFrame:
    """Return the points of one series in date order, with one column per `MacroPoint` field.

    With `as_of`, keep only points whose `known_at` is on or before it.
    Raise `NotLoaded` if none exist.
    """
    raise NotImplementedError


def get_value(
    con: duckdb.DuckDBPyConnection, name: str, *, as_of: dt.date | None = None
) -> MacroPoint:
    """Return the latest point known on `as_of`, or the latest point if `as_of` is None.

    Raise `NotLoaded` if none exists.
    """
    raise NotImplementedError
