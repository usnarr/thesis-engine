import datetime as dt
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from thesischeck import metrics
from thesischeck.config import CardConfig

SPECS: tuple[metrics.MetricSpec, ...] = (
    metrics.MetricSpec(
        name="capex_to_revenue",
        label="Capex to revenue",
        module="capex",
        function="intensity",
        claim_type="capex",
        unit="ratio",
        period="TTM",
        formula_id="capex.capex_to_revenue.v1",
        description="capex / revenue",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="capex_to_cfo",
        label="Capex to operating cash flow",
        module="capex",
        function="intensity",
        claim_type="capex",
        unit="ratio",
        period="TTM",
        formula_id="capex.capex_to_cfo.v1",
        description="capex / cfo",
        point_in_time=True,
        price_based=False,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="capex_to_da",
        label="Capex to D&A",
        module="capex",
        function="intensity",
        claim_type="capex",
        unit="x",
        period="TTM",
        formula_id="capex.capex_to_da.v1",
        description="capex / da",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="capex_growth_less_revenue_growth",
        label="Capex growth less revenue growth",
        module="capex",
        function="intensity",
        claim_type="capex",
        unit="ratio",
        period="TTM",
        formula_id="capex.capex_growth_less_revenue_growth.v1",
        description="capex / capex one year earlier - 1 - revenue_growth",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="maintenance_capex_da",
        label="Maintenance capex, D&A method",
        module="capex",
        function="split",
        claim_type="capex",
        unit="USD",
        period="TTM",
        formula_id="capex.maintenance_capex_da.v1",
        description="da",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="growth_capex_da",
        label="Growth capex, D&A method",
        module="capex",
        function="split",
        claim_type="capex",
        unit="USD",
        period="TTM",
        formula_id="capex.growth_capex_da.v1",
        description="max(0, capex - da)",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="maintenance_capex_ppe",
        label="Maintenance capex, PP&E method",
        module="capex",
        function="split",
        claim_type="capex",
        unit="USD",
        period="TTM",
        formula_id="capex.maintenance_capex_ppe.v1",
        description="capex - growth_capex_ppe",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="growth_capex_ppe",
        label="Growth capex, PP&E method",
        module="capex",
        function="split",
        claim_type="capex",
        unit="USD",
        period="TTM",
        formula_id="capex.growth_capex_ppe.v1",
        description="mean ppe_gross / revenue * revenue increase, between 0 and capex",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="reinvestment_rate",
        label="Reinvestment rate",
        module="capex",
        function="reinvest",
        claim_type="capex",
        unit="ratio",
        period="TTM",
        formula_id="capex.reinvestment_rate.v1",
        description="(capex - da + increase in net working capital) / after-tax operating income",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="roiic_3y",
        label="ROIIC, 3 years",
        module="capex",
        function="reinvest",
        claim_type="capex",
        unit="ratio",
        period="TTM",
        formula_id="capex.roiic_3y.v1",
        description="3-year change in after-tax operating income / change in invested capital",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="self_funded_growth",
        label="Self-funded growth",
        module="capex",
        function="reinvest",
        claim_type="capex",
        unit="ratio",
        period="TTM",
        formula_id="capex.self_funded_growth.v1",
        description="reinvestment_rate * roic",
        point_in_time=True,
        price_based=False,
        higher_is_better=True,
    ),
    metrics.MetricSpec(
        name="asset_life",
        label="Asset life",
        module="capex",
        function="wave",
        claim_type="capex",
        unit="years",
        period="TTM",
        formula_id="capex.asset_life.v1",
        description="ppe_gross / da",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="wave_margin_hit_3y",
        label="Margin hit of the capex wave, year 3",
        module="capex",
        function="wave",
        claim_type="capex",
        unit="ratio",
        period="TTM",
        formula_id="capex.wave_margin_hit_3y.v1",
        description="projected da / revenue in year 3 - da / revenue today",
        point_in_time=True,
        price_based=False,
        higher_is_better=False,
    ),
    metrics.MetricSpec(
        name="alloc_capex",
        label="Cash to capex",
        module="capex",
        function="allocate",
        claim_type="capex",
        unit="ratio",
        period="5Y",
        formula_id="capex.alloc_capex.v1",
        description="sum of capex / sum of cfo",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="alloc_acquisitions",
        label="Cash to acquisitions",
        module="capex",
        function="allocate",
        claim_type="capex",
        unit="ratio",
        period="5Y",
        formula_id="capex.alloc_acquisitions.v1",
        description="sum of acquisitions / sum of cfo",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="alloc_buybacks_net",
        label="Cash to buybacks, net of SBC",
        module="capex",
        function="allocate",
        claim_type="capex",
        unit="ratio",
        period="5Y",
        formula_id="capex.alloc_buybacks_net.v1",
        description="(sum of buybacks - sum of sbc) / sum of cfo",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="alloc_dividends",
        label="Cash to dividends",
        module="capex",
        function="allocate",
        claim_type="capex",
        unit="ratio",
        period="5Y",
        formula_id="capex.alloc_dividends.v1",
        description="sum of dividends / sum of cfo",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="alloc_debt_paydown",
        label="Cash to debt paydown",
        module="capex",
        function="allocate",
        claim_type="capex",
        unit="ratio",
        period="5Y",
        formula_id="capex.alloc_debt_paydown.v1",
        description="(sum of debt_repaid - sum of debt_issued) / sum of cfo",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="alloc_cash_build",
        label="Cash kept",
        module="capex",
        function="allocate",
        claim_type="capex",
        unit="ratio",
        period="5Y",
        formula_id="capex.alloc_cash_build.v1",
        description="change in cash / sum of cfo",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
    metrics.MetricSpec(
        name="alloc_other",
        label="Cash to other uses",
        module="capex",
        function="allocate",
        claim_type="capex",
        unit="ratio",
        period="5Y",
        formula_id="capex.alloc_other.v1",
        description="1 - the six other alloc shares",
        point_in_time=True,
        price_based=False,
        higher_is_better=None,
    ),
)


class WaveYear(BaseModel):
    """`da` is the full projected D&A, from the legacy base and from new capex.

    `margin_hit` is the rise in D&A per dollar of revenue against today.
    """

    year: int
    da: float
    da_share: float
    margin_hit: float


class Wave(BaseModel):
    asset_life: float | None
    legacy_life: float | None
    years: list[WaveYear]
    capex_source: Literal["guidance", "average_intensity"]
    status: str
    warnings: list[str]
    inputs: list[str]
    known_at: dt.date | None


def project_da(
    da: float, ppe_gross: float, ppe_net: float, capex_now: float, capex_plan: Sequence[float]
) -> list[float]:
    """Return the D&A of each year of `capex_plan`.

    `da`, `ppe_gross` and `ppe_net` must be above zero.
    Each year depreciates the spend of earlier years only.
    """
    asset_life = ppe_gross / da
    # The fade from `da` to zero is a triangle, and its area over this span is `ppe_net`.
    legacy_life = 2 * ppe_net / da
    spend = [capex_now, *capex_plan]
    return [
        da * max(0.0, 1 - year / legacy_life)
        + sum(
            amount / asset_life
            for spent, amount in enumerate(spend[:year])
            if spent >= year - asset_life
        )
        for year in range(1, len(spend))
    ]


def intensity(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> list[metrics.Metric]:
    raise NotImplementedError


def split(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> list[metrics.Metric]:
    """Return maintenance and growth capex by two methods: D&A, and gross PP&E per revenue."""
    raise NotImplementedError


def reinvest(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> list[metrics.Metric]:
    raise NotImplementedError


def wave(
    inputs: metrics.Inputs,
    revenue_plan: Sequence[float],
    capex_plan: Sequence[float],
    guided: bool = False,
    *,
    cfg: CardConfig,
) -> Wave:
    """Project D&A over the next three years.

    Both plans hold one amount per year, next year first.
    Set `guided` when `capex_plan` comes from company guidance.
    """
    raise NotImplementedError


def allocate(inputs: metrics.Inputs, back: int = 0, *, cfg: CardConfig) -> list[metrics.Metric]:
    """Return the share of five years of operating cash flow that went to each use."""
    raise NotImplementedError
