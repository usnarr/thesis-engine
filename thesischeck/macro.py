import datetime as dt
import json
import math
import os

import duckdb
import pandas as pd
from pydantic import BaseModel, computed_field

from thesischeck import store
from thesischeck.companies import ITEM_ERRORS, LoadResult, NotLoaded, name_error
from thesischeck.config import ConfigError, Fred
from thesischeck.fetch import Client, parse_json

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

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
SOURCE = "fred"


class MacroPoint(BaseModel):
    name: str
    date: dt.date
    value: float
    known_at: dt.date

    @computed_field
    @property
    def point_id(self) -> str:
        return f"macro:{self.name}:{self.date.isoformat()}"


def parse_observations(body: bytes, scale: float, lag: dt.timedelta) -> tuple[list[tuple], int]:
    """Return (date, value, known_at) rows and the number of unusable observations.

    An observation without a finite value or a valid date is unusable.
    Raise `ValueError` if the body is not a JSON object with an `observations` list.
    """
    try:
        data = parse_json(body)
    except ValueError:
        raise ValueError("the body is not JSON, so it has no observations") from None
    items = data.get("observations") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ValueError("the body has no observations list")
    rows: list[tuple[dt.date, float, dt.date]] = []
    dropped = 0
    for item in items:
        try:
            value = float(item["value"]) * scale
            day = dt.date.fromisoformat(item["date"])
            known_at = day + lag
        except (KeyError, TypeError, ValueError, OverflowError):
            dropped += 1
            continue
        if not math.isfinite(value):
            dropped += 1
            continue
        rows.append((day, value, known_at))
    return rows, dropped


def count_rows(con: duckdb.DuckDBPyConnection, name: str) -> int:
    row = con.execute("SELECT count(*) FROM macro WHERE name = ?", [name]).fetchone()
    return row[0] if row else 0


def is_fresh(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    name: str,
    series_id: str,
    max_age: dt.timedelta | None,
) -> bool:
    """Return True if the last load is younger than `max_age` and stored only `series_id` rows."""
    if max_age is None:
        return False
    stored = con.execute("SELECT DISTINCT series_id FROM macro WHERE name = ?", [name]).fetchall()
    if stored != [(series_id,)]:
        return False
    row = con.execute(
        "SELECT loaded_at FROM loads WHERE source = 'macro' AND \"key\" = ?", [name]
    ).fetchone()
    if row is None:
        return False
    return client.now() - row[0] < max_age


def get_api_key(fred: Fred) -> str:
    """Return the FRED API key. Raise `ConfigError` if its environment variable is unset."""
    key = os.environ.get(fred.api_key_env)
    if not key:
        # An owner can type the key itself in the field, so the message must not show its value.
        raise ConfigError("The environment variable that `fred.api_key_env` names is not set.")
    return key


def load(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    names: list[str] | None = None,
    *,
    max_age: dt.timedelta | None = None,
) -> list[LoadResult]:
    """Fetch the named series, or every configured series if `names` is None, and store them.

    Return one `LoadResult` per series. A series fetched within `max_age` is skipped, unless
    config maps the name to another series id. Then the load replaces the stored rows.
    A series that fails with a `companies.ITEM_ERRORS` error gets the warning `error:<reason>`
    and adds no rows. The load goes on with the next series.
    Raise `ConfigError` for a name that config does not map, or if the API key variable is unset.
    """
    fred = client.cfg.fred
    names = list(fred.series) if names is None else names
    for name in names:
        if name not in fred.series:
            raise ConfigError(f"No FRED series is configured for {name!r}. Add it to fred.series.")
    lag = dt.timedelta(days=fred.lag_days)
    cache_age = dt.timedelta(days=1) if max_age is None else max_age
    results = []
    for name in names:
        series = fred.series[name]
        if is_fresh(con, client, name, series.id, max_age):
            results.append(read_load_result(con, name))
            continue
        api_key = get_api_key(fred)
        try:
            response = client.get(
                FRED_URL,
                source=SOURCE,
                params={"series_id": series.id, "api_key": api_key, "file_type": "json"},
                secret_params=("api_key",),
                max_age=cache_age,
                validate=lambda body: parse_observations(body, 1, lag),
            )
        except ITEM_ERRORS as error:
            results.append(read_load_result(con, name, skipped=False, warning=name_error(error)))
            continue
        rows, missing = parse_observations(response.content, series.scale, lag)
        dropped = {"missing": missing} if missing else {}
        # Within one INSERT, DuckDB keeps the first row of a repeated key, not the last.
        frame = pd.DataFrame(rows, columns=["date", "value", "known_at"]).drop_duplicates(
            "date", keep="last"
        )
        with store.transaction(con):
            con.execute("DELETE FROM macro WHERE name = ? AND series_id <> ?", [name, series.id])
            con.register("new_points", frame)
            try:
                before = count_rows(con, name)
                con.execute(
                    'INSERT OR REPLACE INTO macro (name, series_id, "date", "value", known_at) '
                    'SELECT ?, ?, CAST("date" AS DATE), CAST("value" AS DOUBLE), '
                    "CAST(known_at AS DATE) FROM new_points",
                    [name, series.id],
                )
            finally:
                con.unregister("new_points")
            con.execute(
                'INSERT OR REPLACE INTO loads (source, "key", loaded_at, rows_total, dropped) '
                "VALUES ('macro', ?, ?, ?, ?)",
                [name, response.fetched_at, count_rows(con, name), json.dumps(dropped)],
            )
        total = count_rows(con, name)
        results.append(
            read_load_result(con, name, skipped=False, rows_added=total - before, dropped=dropped)
        )
    return results


def read_load_result(
    con: duckdb.DuckDBPyConnection,
    name: str,
    *,
    skipped: bool = True,
    rows_added: int = 0,
    dropped: dict[str, int] | None = None,
    warning: str | None = None,
) -> LoadResult:
    row = con.execute("SELECT count(*), max(known_at) FROM macro WHERE name = ?", [name]).fetchone()
    total, latest = row if row else (0, None)
    return LoadResult(
        source="macro",
        key=name,
        skipped=skipped,
        rows_added=rows_added,
        rows_total=total,
        dropped=dropped or {},
        latest_known_at=latest,
        warnings=[] if warning is None else [warning],
    )


def get_series(
    con: duckdb.DuckDBPyConnection,
    name: str,
    *,
    start: dt.date | None = None,
    end: dt.date | None = None,
    as_of: dt.date | None = None,
) -> pd.DataFrame:
    """Return the points of one series in date order, with the columns `date, value, known_at`.

    With `as_of`, keep only points whose `known_at` is on or before it.
    Raise `NotLoaded` if the store has no point of the series. A loaded series gives an
    empty frame when no point is in the range.
    """
    where = ["name = ?"]
    args: list[object] = [name]
    for clause, bound in (('"date" >= ?', start), ('"date" <= ?', end), ("known_at <= ?", as_of)):
        if bound is not None:
            where.append(clause)
            args.append(bound)
    rows = con.execute(
        'SELECT "date", "value", known_at FROM macro WHERE '
        + " AND ".join(where)
        + ' ORDER BY "date"',
        args,
    ).fetchall()
    if not rows and count_rows(con, name) == 0:
        raise NotLoaded("macro", name)
    return pd.DataFrame(rows, columns=["date", "value", "known_at"])


def get_value(
    con: duckdb.DuckDBPyConnection, name: str, *, as_of: dt.date | None = None
) -> MacroPoint:
    """Return the latest point known on `as_of`, or the latest point if `as_of` is None.

    Raise `NotLoaded` if none exists.
    """
    frame = get_series(con, name, as_of=as_of)
    if frame.empty:
        raise NotLoaded("macro", name, as_of)
    row = frame.iloc[-1]
    return MacroPoint(name=name, date=row["date"], value=row["value"], known_at=row["known_at"])
