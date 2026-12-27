import datetime as dt
from collections.abc import Collection, Mapping, Sequence

import duckdb
import pandas as pd
from pydantic import BaseModel

from thesischeck import capex, forecast, metrics, profit, value
from thesischeck.config import CardConfig

# The records below have a field `metrics`, which hides the module inside the class body.
from thesischeck.metrics import RankedMetric, Series


class ProfitCard(BaseModel):
    metrics: list[RankedMetric]
    history: list[Series]
    bridge: profit.Bridge


class CapexCard(BaseModel):
    metrics: list[RankedMetric]
    history: list[Series]
    wave: capex.Wave


class ForecastCard(BaseModel):
    scenarios: list[forecast.Forecast]


class Card(BaseModel):
    """All blocks of one ticker. `valuation` rests on the `base` scenario."""

    ticker: str
    as_of: dt.date | None
    known_at: dt.date | None
    profit: ProfitCard
    capex: CapexCard
    forecast: ForecastCard
    valuation: value.Valuation
    warnings: list[str]


def list_metrics() -> list[metrics.MetricSpec]:
    raise NotImplementedError


def metrics_version() -> str:
    """Return a hash that changes when a metric name or a `formula_id` changes."""
    raise NotImplementedError


def compute(
    inputs: metrics.Inputs, names: Collection[str] | None = None, *, cfg: CardConfig
) -> dict[str, metrics.Metric]:
    raise NotImplementedError


def get_metric(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    name: str,
    as_of: dt.date | None = None,
    *,
    cfg: CardConfig,
) -> metrics.Metric:
    """Return one metric as known on `as_of`.

    Raise `UnknownTicker`, `UnknownMetric` or `NotLoaded`.
    """
    raise NotImplementedError


def get_history(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    name: str,
    start: dt.date,
    end: dt.date,
    *,
    cfg: CardConfig,
) -> list[metrics.Metric]:
    """Return one metric per fiscal quarter end from `start` to `end`, oldest first."""
    raise NotImplementedError


def get_panel(
    con: duckdb.DuckDBPyConnection,
    name: str,
    dates: Sequence[dt.date],
    tickers: Sequence[str] | None = None,
    *,
    cfg: CardConfig,
) -> pd.DataFrame:
    """Return the columns `ticker`, `as_of`, `value` and `status`, one row per ticker and date.

    Cover the universe when `tickers` is None. A ticker that is not loaded has no rows.
    """
    raise NotImplementedError


def rank(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    name: str,
    as_of: dt.date | None = None,
    *,
    cfg: CardConfig,
) -> metrics.Rank:
    raise NotImplementedError


def get_peers(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    as_of: dt.date | None = None,
    *,
    cfg: CardConfig,
) -> list[str]:
    """Return the peers from the universe, sorted, without `ticker`.

    The universe has no membership history, so `as_of` does not change the result.
    """
    raise NotImplementedError


def resolve(con: duckdb.DuckDBPyConnection, metric_id: str, *, cfg: CardConfig) -> metrics.Metric:
    """Compute the metric that `metric_id` names again."""
    raise NotImplementedError


def get_forecast(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    scenario: str = "base",
    as_of: dt.date | None = None,
    overrides: Sequence[forecast.Override] = (),
    *,
    cfg: CardConfig,
) -> forecast.Forecast:
    raise NotImplementedError


def get_valuation(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    as_of: dt.date | None = None,
    scenario: str = "base",
    overrides: Sequence[forecast.Override] = (),
    *,
    cfg: CardConfig,
) -> value.Valuation:
    raise NotImplementedError


def get_card(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    as_of: dt.date | None = None,
    overrides: Mapping[str, Sequence[forecast.Override]] | None = None,
    *,
    cfg: CardConfig,
) -> Card:
    """Return the card of `ticker`.

    The keys of `overrides` are `thesis` and `wrong`. A key without overrides adds no scenario.
    """
    raise NotImplementedError
