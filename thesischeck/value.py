import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel

from thesischeck import metrics
from thesischeck.config import CardConfig
from thesischeck.forecast import Assumption, Drivers, Forecast

SPECS: tuple[metrics.MetricSpec, ...] = (
    metrics.MetricSpec(
        name="pe",
        label="P/E",
        module="value",
        function="multiples",
        claim_type="valuation",
        unit="x",
        period="point",
        formula_id="value.pe.v1",
        description="price / eps_diluted",
        point_in_time=True,
        price_based=True,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="forward_pe",
        label="Forward P/E",
        module="value",
        function="multiples",
        claim_type="valuation",
        unit="x",
        period="point",
        formula_id="value.forward_pe.v1",
        description="price / estimated EPS of the next fiscal year",
        point_in_time=False,
        price_based=True,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="ev_sales",
        label="EV to sales",
        module="value",
        function="multiples",
        claim_type="valuation",
        unit="x",
        period="point",
        formula_id="value.ev_sales.v1",
        description="enterprise value / revenue",
        point_in_time=True,
        price_based=True,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="ev_gross_profit",
        label="EV to gross profit",
        module="value",
        function="multiples",
        claim_type="valuation",
        unit="x",
        period="point",
        formula_id="value.ev_gross_profit.v1",
        description="enterprise value / gross_profit",
        point_in_time=True,
        price_based=True,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="ev_ebitda",
        label="EV to EBITDA",
        module="value",
        function="multiples",
        claim_type="valuation",
        unit="x",
        period="point",
        formula_id="value.ev_ebitda.v1",
        description="enterprise value / (operating_income + da)",
        point_in_time=True,
        price_based=True,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="ev_fcf",
        label="EV to FCF",
        module="value",
        function="multiples",
        claim_type="valuation",
        unit="x",
        period="point",
        formula_id="value.ev_fcf.v1",
        description="enterprise value / (cfo - capex)",
        point_in_time=True,
        price_based=True,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="peg",
        label="PEG",
        module="value",
        function="multiples",
        claim_type="valuation",
        unit="x",
        period="point",
        formula_id="value.peg.v1",
        description="pe / (100 * eps_cagr_3y)",
        point_in_time=True,
        price_based=True,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="ev_sales_growth_adjusted",
        label="EV to sales, growth adjusted",
        module="value",
        function="multiples",
        claim_type="valuation",
        unit="x",
        period="point",
        formula_id="value.ev_sales_growth_adjusted.v1",
        description="ev_sales / (100 * revenue_growth)",
        point_in_time=True,
        price_based=True,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="wacc",
        label="WACC",
        module="value",
        function="wacc",
        claim_type="valuation",
        unit="ratio",
        period="point",
        formula_id="value.wacc.v1",
        description="cost of equity and after-tax cost of debt, weighted by market value",
        point_in_time=True,
        price_based=True,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="dcf_value",
        label="DCF value",
        module="value",
        function="dcf",
        claim_type="valuation",
        unit="USD_per_share",
        period="point",
        formula_id="value.dcf_value.v1",
        description="(discounted FCF after SBC + cash - debt - leases) / shares",
        point_in_time=True,
        price_based=True,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="dcf_upside",
        label="DCF upside",
        module="value",
        function="dcf",
        claim_type="valuation",
        unit="ratio",
        period="point",
        formula_id="value.dcf_upside.v1",
        description="dcf_value / price - 1",
        point_in_time=True,
        price_based=True,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="implied_growth",
        label="Implied growth",
        module="value",
        function="reverse_dcf",
        claim_type="valuation",
        unit="ratio",
        period="point",
        formula_id="value.implied_growth.v1",
        description="revenue growth at which the DCF value equals the price",
        point_in_time=True,
        price_based=True,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="implied_margin",
        label="Implied operating margin",
        module="value",
        function="reverse_dcf",
        claim_type="valuation",
        unit="ratio",
        period="point",
        formula_id="value.implied_margin.v1",
        description="operating margin at which the DCF value equals the price",
        point_in_time=True,
        price_based=True,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="epv_value",
        label="EPV",
        module="value",
        function="epv",
        claim_type="valuation",
        unit="USD_per_share",
        period="point",
        formula_id="value.epv_value.v1",
        description="(normal after-tax operating income / wacc + cash - debt - leases) / shares",
        point_in_time=True,
        price_based=True,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="residual_value",
        label="Residual income value",
        module="value",
        function="residual",
        claim_type="valuation",
        unit="USD_per_share",
        period="point",
        formula_id="value.residual_value.v1",
        description="(equity + discounted income above the cost of equity) / shares",
        point_in_time=True,
        price_based=True,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="prob_above_price",
        label="Probability above price",
        module="value",
        function="sample",
        claim_type="valuation",
        unit="ratio",
        period="point",
        formula_id="value.prob_above_price.v1",
        description="share of sampled DCF values above the price",
        point_in_time=True,
        price_based=True,
        higher_is_better=True,
    ),
)


class Wacc(BaseModel):
    value: float | None
    cost_of_equity: float | None
    cost_of_debt: float | None
    beta: float | None
    risk_free: float | None
    erp: float | None
    tax_rate: float | None
    equity_weight: float | None
    debt_weight: float | None
    status: str
    warnings: list[str]


class Dcf(BaseModel):
    value_per_share: float | None
    enterprise_value: float | None
    equity_value: float | None
    terminal_value_share: float | None
    wacc: float
    terminal_growth: float
    status: str
    warnings: list[str]


class Grid(BaseModel):
    """DCF values per share. `values` holds one list per row. None means no value exists."""

    row_name: str
    col_name: str
    rows: list[float]
    cols: list[float]
    values: list[list[float | None]]


class Sample(BaseModel):
    n: int
    seed: int
    failed: int
    p5: float | None
    p25: float | None
    p50: float | None
    p75: float | None
    p95: float | None
    prob_above_price: float | None


class RangeLine(BaseModel):
    """The value per share of one model. `mid` is the model value."""

    model: str
    label: str
    low: float | None
    mid: float | None
    high: float | None
    status: str
    note: str


class Valuation(BaseModel):
    valuation_id: str
    ticker: str
    as_of: dt.date | None
    known_at: dt.date | None
    price: float
    price_date: dt.date
    forecast_scenario: str
    wacc: Wacc
    multiples: list[metrics.RankedMetric]
    dcf: Dcf
    dcf_value: float | None
    dcf_value_sbc_added: float | None
    implied_growth: float | None
    implied_margin: float | None
    epv: float | None
    residual_value: float | None
    grids: list[Grid]
    sample: Sample | None
    prob_above_price: float | None
    range: list[RangeLine]
    assumptions: list[Assumption]
    warnings: list[str]
    inputs: list[str]


def beta(
    returns: Sequence[float],
    market_returns: Sequence[float],
    min_points: int = 24,
    *,
    cfg: CardConfig,
) -> tuple[float, list[str]]:
    """Return beta within the configured bounds and its warnings.

    Both series are monthly and cover the same months. Below `min_points` months, beta is 1.0.
    """
    raise NotImplementedError


def wacc(inputs: metrics.Inputs, erp: float, *, cfg: CardConfig) -> Wacc:
    raise NotImplementedError


def cap_growth(terminal_growth: float, risk_free: float) -> tuple[float, list[str]]:
    """Return the terminal growth, kept below the risk-free rate, and its warnings."""
    raise NotImplementedError


def dcf(
    forecast: Forecast,
    wacc: float,
    terminal_growth: float,
    cash: float,
    debt: float,
    shares: float,
    sbc_added: bool = False,
) -> Dcf:
    """Discount the forecast at year ends. `debt` includes leases.

    With `sbc_added`, use the cash flow that does not count SBC as a cost.
    """
    raise NotImplementedError


def reverse_dcf(
    drivers: Drivers,
    price: float,
    wacc: float,
    cash: float,
    debt: float,
    solve: Literal["growth", "margin"] = "growth",
    hold_years: int = 5,
) -> tuple[float | None, list[str]]:
    """Return the growth or the margin at which the DCF value equals `price`, and the warnings.

    `hold_years` is the `by_year` of the solved override. `debt` includes leases.
    """
    raise NotImplementedError


def epv(inputs: metrics.Inputs, wacc: float, *, cfg: CardConfig) -> metrics.Metric:
    """Return the value per share of current earnings without growth."""
    raise NotImplementedError


def residual(
    inputs: metrics.Inputs, cost_of_equity: float, years: int = 5, *, cfg: CardConfig
) -> metrics.Metric:
    """Return equity plus residual income per share.

    ROE moves to `cost_of_equity` over `years`.
    """
    raise NotImplementedError


def multiples(inputs: metrics.Inputs, *, cfg: CardConfig) -> list[metrics.Metric]:
    raise NotImplementedError


def grid(drivers: Drivers, wacc: float, cash: float, debt: float) -> list[Grid]:
    """Return two DCF grids: WACC against terminal growth, and start growth against margin.

    `debt` includes leases.
    """
    raise NotImplementedError


def sample(
    drivers: Drivers,
    wacc: float,
    cash: float,
    debt: float,
    price: float,
    sd: Mapping[str, float],
    n: int,
    seed: int,
) -> Sample:
    """Return the spread of `n` DCF values from normal draws. Equal seeds give equal results.

    `sd` holds the standard deviation of `growth`, `margin`, `capex` and `wacc`.
    `debt` includes leases.
    """
    raise NotImplementedError


# This name shadows the builtin, so no code in this module can call the builtin `range`.
def range(
    inputs: metrics.Inputs,
    dcf: Dcf,
    dcf_sbc_added: Dcf,
    grid: Grid,
    epv: metrics.Metric,
    residual: metrics.Metric,
    multiples: Sequence[metrics.RankedMetric],
    sample: Sample | None,
) -> list[RangeLine]:
    """Return one line per model, in a fixed order, for display only.

    `grid` is the one of WACC against terminal growth. No line blends models or shows the price.
    """
    raise NotImplementedError
