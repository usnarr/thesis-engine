import datetime as dt
import statistics
from collections.abc import Mapping, Sequence
from typing import Literal

import duckdb
from pydantic import BaseModel, ConfigDict, model_validator

from thesischeck import facts, periods
from thesischeck.config import CardConfig

Period = Literal["TTM", "Q", "5Y", "point"]
Status = Literal["ok", "not_meaningful", "unknown"]


class Metric(BaseModel):
    metric_id: str
    ticker: str
    name: str
    value: float | None
    unit: str
    period: Period
    period_end: dt.date | None
    as_of: dt.date
    known_at: dt.date | None
    formula_id: str
    inputs: list[str]
    status: Status
    warnings: list[str]

    @model_validator(mode="after")
    def check_value_fits_status(self) -> "Metric":
        if (self.value is not None) != (self.status == "ok"):
            raise ValueError(
                f"{self.name} has the value {self.value} with the status {self.status}. "
                "Set a value if the status is ok, else None."
            )
        return self


class Market(BaseModel):
    """The price and the risk-free rate, each with its own date.

    `risk_free_date` is the observation date. The rate was known on `risk_free_known_at`.
    The two return lists are monthly, oldest first, and cover the same months.
    """

    price: float
    price_date: dt.date
    risk_free: float
    risk_free_date: dt.date
    risk_free_known_at: dt.date
    returns: list[float]
    market_returns: list[float]
    eps_estimate: float | None


class MetricSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    label: str
    module: str
    function: str
    claim_type: str
    unit: str
    period: Period
    formula_id: str
    description: str
    point_in_time: bool
    price_based: bool
    higher_is_better: bool | None


class Rank(BaseModel):
    name: str
    peer_median: float | None
    peer_percentile: float | None
    peer_n: int
    own_median: float | None
    own_percentile: float | None
    own_n: int
    warnings: list[str]


class RankedMetric(BaseModel):
    metric: Metric
    rank: Rank | None


class Series(BaseModel):
    name: str
    period: Literal["Q", "TTM"]
    points: list[Metric]


class Inputs(BaseModel):
    """What the formulas of one ticker read. `quarters` is one shared grid, oldest first.

    `data_date` is the latest `known_at` in the object, the market dates included.
    """

    ticker: str
    as_of: dt.date | None
    data_date: dt.date
    quarters: dict[str, list[facts.Value]]
    kinds: dict[str, facts.Kind]
    market: Market | None

    def q(self, metric: str, back: int = 0) -> facts.Value | None:
        """Return the quarter `back` places before the latest one, or None beyond the grid."""
        series = self.quarters[metric]
        return series[-1 - back] if back < len(series) else None

    def ttm(self, metric: str, back: int = 0) -> facts.Value | None:
        """Return the year that ends at quarter `back`, or None beyond the grid.

        A metric that does not add up over time gives its value at that quarter.
        """
        last = self.q(metric, back)
        kind = self.kinds[metric]
        if last is None or kind not in periods.SUM_KINDS:
            return last
        series = self.quarters[metric]
        end = len(series) - back
        return periods.sum_ttm(series[max(0, end - 4) : end], kind)

    def avg(self, metric: str, back: int = 0) -> float | None:
        """Return the mean of quarter `back` and the quarter one year earlier."""
        now, then = self.q(metric, back), self.q(metric, back + 4)
        if now is None or then is None or now.value is None or then.value is None:
            return None
        return (now.value + then.value) / 2


def load_inputs(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    *,
    as_of: dt.date | None = None,
    market: bool = True,
) -> Inputs:
    """Read the quarters and the market data of `ticker` that were known on `as_of`.

    Per-share values and share counts are on the share basis of `as_of`.
    `Inputs.market` is None when `market` is off, or when a price or the rate is not loaded.
    Raise `UnknownTicker`, or `NotLoaded` if the ticker has no facts.
    """
    raise NotImplementedError


def divide(
    num: float | None, den: float | None, *, tiny_ref: float | None = None, cfg: CardConfig
) -> tuple[float | None, str, list[str]]:
    """Return the ratio, its status and its warnings.

    Pass `tiny_ref` when `den` is a change: a `den` below `cfg.tiny_base` of it has no meaning.
    A missing input gives `unknown` without a warning, because only the caller knows its name.
    """
    if num is None or den is None:
        return None, "unknown", []
    if den == 0:
        return None, "not_meaningful", ["zero_denominator"]
    if tiny_ref is not None and abs(den) < cfg.tiny_base * tiny_ref:
        return None, "not_meaningful", ["tiny_base"]
    if den < 0:
        return None, "not_meaningful", ["negative_denominator"]
    return num / den, "ok", []


def grow(
    now: float | None, then: float | None, years: float = 1.0
) -> tuple[float | None, str, list[str]]:
    """Return the growth per year over `years`, its status and its warnings.

    A fall to zero is -1.0 over one year. It has no yearly rate over more years.
    """
    if now is None or then is None:
        return None, "unknown", []
    if then <= 0 or now < 0 or (now == 0 and years > 1):
        return None, "not_meaningful", ["sign_flip"]
    return (now / then) ** (1 / years) - 1, "ok", []


def percentile(history: Sequence[float], x: float) -> float | None:
    """Return the share of `history` that is at or below `x`, or None without history."""
    if not history:
        return None
    return sum(value <= x for value in history) / len(history)


def slope(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Return the least-squares slope, or None below two points."""
    if len(xs) < 2:
        return None
    return statistics.linear_regression(xs, ys).slope


def find_spec(specs: Sequence[MetricSpec], name: str) -> MetricSpec:
    return next(spec for spec in specs if spec.name == name)


def name_missing(used: Mapping[str, facts.Value | None]) -> list[str]:
    """Return a `missing:<name>` warning per None. `make` names an empty `Value` itself."""
    return [f"missing:{name}" for name, value in used.items() if value is None]


def make(
    inputs: Inputs,
    spec: MetricSpec,
    value: float | None,
    status: str,
    warnings: Sequence[str],
    used: Sequence[facts.Value | Metric | None],
) -> Metric:
    """Build the metric of `spec` with the fact ids, warnings and dates of `used`.

    An input without a value overrides `value` and `status`. A missing fact gives `unknown`.
    A metric that is not `ok` passes its status on, and `unknown` wins over `not_meaningful`.
    The caller names a None in `used` with `name_missing`.
    If `spec` is price-based, `known_at` also counts `price_date` and `risk_free_known_at`.
    """
    present = [item for item in used if item is not None]
    empty = [
        item.metric for item in present if isinstance(item, facts.Value) and item.value is None
    ]
    failed = [item for item in present if isinstance(item, Metric) and item.status != "ok"]
    if empty or len(present) < len(used) or any(item.status == "unknown" for item in failed):
        status = "unknown"
    elif failed:
        status = "not_meaningful"

    known = [item.known_at for item in present if item.known_at is not None]
    if spec.price_based and inputs.market is not None:
        known += [inputs.market.price_date, inputs.market.risk_free_known_at]
    ends = [item.period_end for item in present if item.period_end is not None]
    as_of = inputs.as_of or inputs.data_date
    return Metric.model_validate(
        {
            "metric_id": f"m:{inputs.ticker}:{spec.name}:{as_of.isoformat()}",
            "ticker": inputs.ticker,
            "name": spec.name,
            "value": value if status == "ok" else None,
            "unit": spec.unit,
            "period": spec.period,
            "period_end": max(ends, default=None),
            "as_of": as_of,
            "known_at": max(known, default=None),
            "formula_id": spec.formula_id,
            "inputs": periods.merge(
                [item.ids if isinstance(item, facts.Value) else item.inputs for item in present]
            ),
            "status": status,
            "warnings": periods.merge(
                [
                    warnings,
                    *(item.warnings for item in present),
                    [f"missing:{name}" for name in empty],
                    [f"upstream:{item.name}" for item in failed],
                ]
            ),
        }
    )
