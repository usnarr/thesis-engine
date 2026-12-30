import datetime as dt
from typing import Literal

from pydantic import BaseModel

from thesischeck import metrics
from thesischeck.config import CardConfig

SPECS: tuple[metrics.MetricSpec, ...] = (
    metrics.MetricSpec(
        name="gross_margin",
        label="Gross margin",
        module="profit",
        function="margins",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.gross_margin.v1",
        description="gross_profit / revenue",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="operating_margin",
        label="Operating margin",
        module="profit",
        function="margins",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.operating_margin.v1",
        description="operating_income / revenue",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="ebitda_margin",
        label="EBITDA margin",
        module="profit",
        function="margins",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.ebitda_margin.v1",
        description="(operating_income + da) / revenue",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="net_margin",
        label="Net margin",
        module="profit",
        function="margins",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.net_margin.v1",
        description="net_income / revenue",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="fcf_margin",
        label="FCF margin",
        module="profit",
        function="margins",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.fcf_margin.v1",
        description="(cfo - capex) / revenue",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="fcf_margin_after_sbc",
        label="FCF margin after SBC",
        module="profit",
        function="margins",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.fcf_margin_after_sbc.v1",
        description="(cfo - capex - sbc) / revenue",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="incremental_operating_margin",
        label="Incremental operating margin",
        module="profit",
        function="margins",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.incremental_operating_margin.v1",
        description="change in operating_income / change in revenue, over one year",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="operating_margin_trend_5y",
        label="Operating margin trend, 5 years",
        module="profit",
        function="margins",
        claim_type="profitability",
        unit="ratio",
        period="5Y",
        formula_id="profit.operating_margin_trend_5y.v1",
        description="least-squares slope per year of operating_margin over 20 quarters",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="revenue_growth",
        label="Revenue growth",
        module="profit",
        function="growth",
        claim_type="growth",
        unit="ratio",
        period="TTM",
        formula_id="profit.revenue_growth.v1",
        description="revenue / revenue one year earlier - 1",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="revenue_cagr_3y",
        label="Revenue CAGR, 3 years",
        module="profit",
        function="growth",
        claim_type="growth",
        unit="ratio",
        period="TTM",
        formula_id="profit.revenue_cagr_3y.v1",
        description="(revenue / revenue three years earlier) ** (1/3) - 1",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="operating_income_growth",
        label="Operating income growth",
        module="profit",
        function="growth",
        claim_type="growth",
        unit="ratio",
        period="TTM",
        formula_id="profit.operating_income_growth.v1",
        description="operating_income / operating_income one year earlier - 1",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="eps_growth",
        label="EPS growth",
        module="profit",
        function="growth",
        claim_type="growth",
        unit="ratio",
        period="TTM",
        formula_id="profit.eps_growth.v1",
        description="eps_diluted / eps_diluted one year earlier - 1",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="eps_cagr_3y",
        label="EPS CAGR, 3 years",
        module="profit",
        function="growth",
        claim_type="growth",
        unit="ratio",
        period="TTM",
        formula_id="profit.eps_cagr_3y.v1",
        description="(eps_diluted / eps_diluted three years earlier) ** (1/3) - 1",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="fcf_growth",
        label="FCF growth",
        module="profit",
        function="growth",
        claim_type="growth",
        unit="ratio",
        period="TTM",
        formula_id="profit.fcf_growth.v1",
        description="(cfo - capex) / (cfo - capex) one year earlier - 1",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="tax_rate",
        label="Tax rate",
        module="profit",
        function="returns",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.tax_rate.v1",
        description="tax / pretax_income within bounds, or the statutory rate on a loss",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="roic",
        label="ROIC",
        module="profit",
        function="returns",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.roic.v1",
        description="operating_income * (1 - tax_rate) / average invested capital",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="roe",
        label="ROE",
        module="profit",
        function="returns",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.roe.v1",
        description="net_income / average equity",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="roa",
        label="ROA",
        module="profit",
        function="returns",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.roa.v1",
        description="net_income / average total_assets",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="roic_less_wacc",
        label="ROIC less WACC",
        module="profit",
        function="returns",
        claim_type="profitability",
        unit="ratio",
        period="TTM",
        formula_id="profit.roic_less_wacc.v1",
        description="roic - wacc",
        point_in_time=True,
        price_based=True,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="asset_turnover",
        label="Asset turnover",
        module="profit",
        function="dupont",
        claim_type="profitability",
        unit="x",
        period="TTM",
        formula_id="profit.asset_turnover.v1",
        description="revenue / average total_assets",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="equity_multiplier",
        label="Equity multiplier",
        module="profit",
        function="dupont",
        claim_type="profitability",
        unit="x",
        period="TTM",
        formula_id="profit.equity_multiplier.v1",
        description="average total_assets / average equity",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="cash_conversion",
        label="Cash conversion",
        module="profit",
        function="quality",
        claim_type="quality",
        unit="x",
        period="TTM",
        formula_id="profit.cash_conversion.v1",
        description="cfo / net_income",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="accruals_ratio",
        label="Accruals ratio",
        module="profit",
        function="quality",
        claim_type="quality",
        unit="ratio",
        period="TTM",
        formula_id="profit.accruals_ratio.v1",
        description="(net_income - cfo) / average total_assets",
        point_in_time=True,
        price_based=False,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="sbc_share",
        label="SBC share of revenue",
        module="profit",
        function="quality",
        claim_type="quality",
        unit="ratio",
        period="TTM",
        formula_id="profit.sbc_share.v1",
        description="sbc / revenue",
        point_in_time=True,
        price_based=False,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="dilution",
        label="Dilution",
        module="profit",
        function="quality",
        claim_type="quality",
        unit="ratio",
        period="TTM",
        formula_id="profit.dilution.v1",
        description="shares_diluted / shares_diluted one year earlier - 1",
        point_in_time=True,
        price_based=False,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="f_score",
        label="F-score",
        module="profit",
        function="score",
        claim_type="quality",
        unit="score",
        period="TTM",
        formula_id="profit.f_score.v1",
        description="number of passed tests, out of nine, against the prior year",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="rule_of_40",
        label="Rule of 40",
        module="profit",
        function="score",
        claim_type="quality",
        unit="ratio",
        period="TTM",
        formula_id="profit.rule_of_40.v1",
        description="revenue_growth + fcf_margin",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="operating_leverage",
        label="Operating leverage",
        module="profit",
        function="score",
        claim_type="quality",
        unit="x",
        period="TTM",
        formula_id="profit.operating_leverage.v1",
        description="operating_income_growth / revenue_growth",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="net_debt",
        label="Net debt",
        module="profit",
        function="leverage",
        claim_type="balance_sheet",
        unit="USD",
        period="TTM",
        formula_id="profit.net_debt.v1",
        description="debt + leases - cash",
        point_in_time=True,
        price_based=False,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="net_debt_to_ebitda",
        label="Net debt to EBITDA",
        module="profit",
        function="leverage",
        claim_type="balance_sheet",
        unit="x",
        period="TTM",
        formula_id="profit.net_debt_to_ebitda.v1",
        description="net_debt / (operating_income + da)",
        point_in_time=True,
        price_based=False,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="interest_coverage",
        label="Interest coverage",
        module="profit",
        function="leverage",
        claim_type="balance_sheet",
        unit="x",
        period="TTM",
        formula_id="profit.interest_coverage.v1",
        description="operating_income / interest_expense",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
)

# Shared steps of other formulas. They stay out of `SPECS`, so no claim can name them.
NOPAT = metrics.MetricSpec(
    name="nopat",
    label="NOPAT",
    module="profit",
    function="nopat",
    claim_type="profitability",
    unit="USD",
    period="TTM",
    formula_id="profit.nopat.v1",
    description="operating_income * (1 - tax_rate)",
    point_in_time=True,
    price_based=False,
    higher_is_better=True,
)
INVESTED_CAPITAL = metrics.MetricSpec(
    name="invested_capital",
    label="Invested capital",
    module="profit",
    function="invested_capital",
    claim_type="balance_sheet",
    unit="USD",
    period="point",
    formula_id="profit.invested_capital.v1",
    description="debt + leases + equity - cash",
    point_in_time=True,
    price_based=False,
    higher_is_better=None,
)


class Bridge(BaseModel):
    """The change in operating margin. `total` is the sum of `gross`, `rd`, `sga` and `other`."""

    from_end: dt.date
    to_end: dt.date
    total: float | None
    gross: float | None
    rd: float | None
    sga: float | None
    other: float | None
    status: str
    warnings: list[str]
    inputs: list[str]
    known_at: dt.date | None


def tax_rate(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> metrics.Metric:
    """Return the tax rate within the configured bounds.

    A loss or a missing pretax income gives the statutory rate with status `ok`.
    """
    spec = metrics.find_spec(SPECS, "tax_rate")
    pretax = inputs.ttm("pretax_income", back)
    if pretax is None or pretax.value is None:
        # `make` turns an empty input into `unknown`, so pass only its warnings.
        warnings = ["tax_rate_statutory", *(pretax.warnings if pretax else [])]
        return metrics.make(inputs, spec, cfg.tax_statutory, "ok", warnings, [])
    if pretax.value <= 0:
        return metrics.make(inputs, spec, cfg.tax_statutory, "ok", ["tax_rate_statutory"], [pretax])

    tax = inputs.ttm("tax", back)
    if tax is None or tax.value is None:
        missing = metrics.name_missing({"tax": tax})
        return metrics.make(inputs, spec, None, "unknown", missing, [tax, pretax])
    rate = tax.value / pretax.value
    bounded = min(max(rate, cfg.tax_min), cfg.tax_max)
    warnings = [] if bounded == rate else ["tax_rate_bounded"]
    return metrics.make(inputs, spec, bounded, "ok", warnings, [tax, pretax])


def nopat(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> metrics.Metric:
    income = inputs.ttm("operating_income", back)
    rate = tax_rate(inputs, back, cfg=cfg)
    if income is None or income.value is None or rate.value is None:
        missing = metrics.name_missing({"operating_income": income})
        return metrics.make(inputs, NOPAT, None, "unknown", missing, [income, rate])
    return metrics.make(inputs, NOPAT, income.value * (1 - rate.value), "ok", [], [income, rate])


def invested_capital(inputs: metrics.Inputs, back: int = 0) -> metrics.Metric:
    """Return the capital at the quarter end. Without a lease value, leave leases out and warn."""
    parts = {name: inputs.q(name, back) for name in ("debt", "equity", "cash")}
    warnings = metrics.name_missing(parts)
    leases = inputs.q("leases", back)
    if leases is None or leases.value is None:
        warnings += ["leases_missing", *(leases.warnings if leases else [])]
    else:
        parts["leases"] = leases

    amounts = {name: part.value for name, part in parts.items() if part and part.value is not None}
    # `make` drops this sum when a part has no value.
    total = sum(-amount if name == "cash" else amount for name, amount in amounts.items())
    return metrics.make(inputs, INVESTED_CAPITAL, total, "ok", warnings, list(parts.values()))


def roic(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> metrics.Metric:
    profit = nopat(inputs, back, cfg=cfg)
    now, then = invested_capital(inputs, back), invested_capital(inputs, back + 4)
    average = None if now.value is None or then.value is None else (now.value + then.value) / 2
    value, status, warnings = metrics.divide(profit.value, average, cfg=cfg)
    spec = metrics.find_spec(SPECS, "roic")
    return metrics.make(inputs, spec, value, status, warnings, [profit, now, then])


def margins(
    inputs: metrics.Inputs,
    back: int = 0,
    period: Literal["TTM", "Q"] = "TTM",
    *,
    cfg: CardConfig,
) -> list[metrics.Metric]:
    raise NotImplementedError


def growth(inputs: metrics.Inputs, back: int = 0) -> list[metrics.Metric]:
    raise NotImplementedError


def bridge(
    inputs: metrics.Inputs, back_from: int = 4, back_to: int = 0, *, cfg: CardConfig
) -> Bridge:
    """Split the change in operating margin from quarter `back_from` to quarter `back_to`.

    If an input is missing, every part is None.
    """
    raise NotImplementedError


def returns(
    inputs: metrics.Inputs, back: int = 0, wacc: float | None = None, *, cfg: CardConfig
) -> list[metrics.Metric]:
    """Return the return metrics. `roic_less_wacc` is `unknown` when `wacc` is None."""
    raise NotImplementedError


def dupont(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> list[metrics.Metric]:
    raise NotImplementedError


def quality(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> list[metrics.Metric]:
    raise NotImplementedError


def score(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> list[metrics.Metric]:
    raise NotImplementedError


def leverage(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> list[metrics.Metric]:
    raise NotImplementedError
