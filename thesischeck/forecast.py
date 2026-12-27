import datetime as dt
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from thesischeck import metrics
from thesischeck.config import CardConfig

LINES: tuple[str, ...] = (
    "revenue_growth",
    "gross_margin",
    "rd_share",
    "sga_share",
    "operating_margin",
    "tax_rate",
    "capex_share",
    "nwc_share",
    "sbc_share",
    "share_change",
)


class Assumption(BaseModel):
    """`source_ids` holds fact ids, a note id or a claim id."""

    name: str
    value: float
    source: Literal["history", "guidance", "claim", "config", "bound"]
    source_ids: list[str]
    note: str


class Override(BaseModel):
    """A target for one of `LINES`, reached in forecast year `by_year`."""

    line: str
    value: float
    by_year: int
    source: Literal["claim", "guidance"]
    source_ids: list[str]


class Drivers(BaseModel):
    """The base year and the yearly rates. A `_share` is a fraction of revenue.

    Growth holds at `growth_start` to year `fade_from`, then moves to `growth_end`.
    """

    revenue: float
    growth_start: float
    growth_end: float
    years: int
    fade_from: int
    gross_margin: float
    rd_share: float
    sga_share: float
    other_share: float
    tax_rate: float
    da: float | None
    ppe_gross: float | None
    ppe_net: float | None
    capex: float
    capex_share: float
    nwc_share: float
    sbc_share: float
    share_change: float
    shares: float
    base_end: dt.date
    assumptions: list[Assumption]
    warnings: list[str]
    inputs: list[str]
    known_at: dt.date | None


class ForecastYear(BaseModel):
    """One forecast year. `fcf` counts SBC as a cost, `fcf_sbc_added` does not."""

    year: int
    period_end: dt.date
    revenue: float
    revenue_growth: float
    gross_margin: float
    rd_share: float
    sga_share: float
    other_share: float
    operating_margin: float
    operating_income: float
    tax: float
    da: float
    capex: float
    nwc_change: float
    sbc: float
    fcf: float
    fcf_sbc_added: float
    shares_diluted: float


class Forecast(BaseModel):
    forecast_id: str
    ticker: str
    as_of: dt.date | None
    known_at: dt.date | None
    scenario: Literal["base", "thesis", "wrong"]
    years: list[ForecastYear]
    assumptions: list[Assumption]
    flags: list[str]
    warnings: list[str]
    inputs: list[str]


def derive(
    inputs: metrics.Inputs, years: int, terminal_growth: float, *, cfg: CardConfig
) -> Drivers:
    """Read the drivers from the history, with one assumption per driver.

    Pass `terminal_growth` after `value.cap_growth`.
    """
    raise NotImplementedError


def build(
    drivers: Drivers,
    scenario: str = "base",
    overrides: Sequence[Override] = (),
    self_funded_growth: float | None = None,
    best_margin: float | None = None,
) -> Forecast:
    """Project the drivers year by year.

    On one line, a `claim` override wins over `guidance`, and the first wins within one source.
    `self_funded_growth` and `best_margin` are the limits that the flags compare with.
    """
    raise NotImplementedError


def to_override(
    metric: str,
    target: float,
    window_months: int | None,
    source: Literal["claim", "guidance"],
    source_id: str,
) -> Override | None:
    """Return the override for a target on `metric`, or None if no forecast line matches it."""
    raise NotImplementedError
