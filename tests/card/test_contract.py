import datetime as dt
import inspect
from collections.abc import Callable
from typing import Any, get_args, get_type_hints

import pytest
from pydantic import BaseModel, ValidationError

from thesischeck import capex, metrics, profit, value
from thesischeck.config import CardConfig

from .acme import DATA_DATE

PRICE_BASED = {
    "pe",
    "forward_pe",
    "ev_sales",
    "ev_gross_profit",
    "ev_ebitda",
    "ev_fcf",
    "peg",
    "ev_sales_growth_adjusted",
    "wacc",
    "dcf_value",
    "dcf_upside",
    "implied_growth",
    "implied_margin",
    "epv_value",
    "residual_value",
    "prob_above_price",
    "roic_less_wacc",
}


def date_metric(
    inputs: metrics.Inputs, spec: metrics.MetricSpec, **market_dates: dt.date
) -> dt.date | None:
    """Return the `known_at` of a metric of `spec` that uses the latest revenue."""
    assert inputs.market is not None
    market = inputs.market.model_copy(update=market_dates)
    dated = inputs.model_copy(update={"market": market})
    return metrics.make(dated, spec, 1.0, "ok", [], [inputs.q("revenue")]).known_at


@pytest.mark.parametrize(
    "func",
    [
        profit.bridge,
        profit.dupont,
        profit.quality,
        profit.leverage,
        capex.intensity,
        capex.split,
        capex.allocate,
        capex.wave,
        value.multiples,
        value.residual,
    ],
)
def test_formula_requires_the_card_config_as_a_keyword(func: Callable[..., Any]):
    param = inspect.signature(func).parameters["cfg"]

    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty
    assert get_type_hints(func)["cfg"] is CardConfig


def test_divide_reports_a_tiny_base_when_the_denominator_is_tiny_and_negative(
    card_cfg: CardConfig,
):
    found = metrics.divide(100, -5, tiny_ref=1000, cfg=card_cfg)

    assert found == (None, "not_meaningful", ["tiny_base"])


@pytest.mark.parametrize("years", [2.0, 3.0])
def test_grow_is_not_meaningful_when_the_end_is_zero_over_several_years(years: float):
    assert metrics.grow(0, 512, years) == (None, "not_meaningful", ["sign_flip"])


def test_grow_is_a_full_loss_when_the_end_is_zero_after_one_year():
    assert metrics.grow(0, 512) == (-1.0, "ok", [])


def test_a_lower_share_of_cash_flow_spent_on_capex_is_better():
    assert metrics.find_spec(capex.SPECS, "capex_to_cfo").higher_is_better is False


def test_make_refuses_the_status_ok_without_a_value(acme: metrics.Inputs):
    with pytest.raises(ValidationError, match="roic has the value None with the status ok"):
        metrics.make(acme, metrics.find_spec(profit.SPECS, "roic"), None, "ok", [], [])


@pytest.mark.parametrize("status", ["not_meaningful", "unknown"])
def test_metric_refuses_a_value_when_the_status_is_not_ok(
    acme: metrics.Inputs, card_cfg: CardConfig, status: str
):
    data = profit.roic(acme, cfg=card_cfg).model_dump()

    with pytest.raises(ValidationError, match=f"with the status {status}"):
        metrics.Metric.model_validate({**data, "status": status})


@pytest.mark.parametrize("model", [metrics.Market, metrics.MetricSpec])
def test_every_field_that_refuses_none_is_required(model: type[BaseModel]):
    optional = [
        name
        for name, field in model.model_fields.items()
        if type(None) not in get_args(field.annotation) and not field.is_required()
    ]

    assert optional == []


@pytest.mark.parametrize("spec", [*profit.SPECS, *capex.SPECS, *value.SPECS], ids=lambda s: s.name)
def test_only_a_metric_that_reads_the_market_is_price_based(spec: metrics.MetricSpec):
    assert spec.price_based is (spec.name in PRICE_BASED)


def test_a_price_based_metric_outside_valuation_is_known_from_the_price_date(
    acme: metrics.Inputs,
):
    spec = metrics.find_spec(profit.SPECS, "roic_less_wacc")
    price_date = dt.date(2025, 3, 7)

    assert spec.claim_type == "profitability"
    assert date_metric(acme, spec, price_date=price_date) == price_date


def test_a_price_based_metric_is_known_from_the_rate_when_the_rate_is_known_last(
    acme: metrics.Inputs,
):
    known_at = date_metric(
        acme,
        metrics.find_spec(value.SPECS, "wacc"),
        price_date=dt.date(2025, 3, 5),
        risk_free_date=dt.date(2025, 3, 4),
        risk_free_known_at=dt.date(2025, 3, 7),
    )

    assert known_at == dt.date(2025, 3, 7)


def test_a_metric_that_is_not_price_based_ignores_the_market_dates(acme: metrics.Inputs):
    known_at = date_metric(
        acme,
        metrics.find_spec(profit.SPECS, "roic"),
        price_date=dt.date(2025, 3, 5),
        risk_free_known_at=dt.date(2025, 3, 7),
    )

    assert known_at == DATA_DATE
