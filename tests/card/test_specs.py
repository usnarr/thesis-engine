import re
from typing import NamedTuple

import pytest

from thesischeck import capex, facts, profit, value

SPECS = {"profit": profit.SPECS, "capex": capex.SPECS, "value": value.SPECS}
JOINED = [spec for specs in SPECS.values() for spec in specs]


class Group(NamedTuple):
    module: str
    function: str | None
    claim_type: str
    period: str
    names: str


GROUPS = [
    Group(
        "profit",
        "margins",
        "profitability",
        "TTM",
        "gross_margin operating_margin ebitda_margin net_margin fcf_margin fcf_margin_after_sbc "
        "incremental_operating_margin",
    ),
    Group("profit", "margins", "profitability", "5Y", "operating_margin_trend_5y"),
    Group(
        "profit",
        "growth",
        "growth",
        "TTM",
        "revenue_growth revenue_cagr_3y operating_income_growth eps_growth eps_cagr_3y fcf_growth",
    ),
    Group("profit", "returns", "profitability", "TTM", "tax_rate roic roe roa roic_less_wacc"),
    Group("profit", "dupont", "profitability", "TTM", "asset_turnover equity_multiplier"),
    Group(
        "profit", "quality", "quality", "TTM", "cash_conversion accruals_ratio sbc_share dilution"
    ),
    Group("profit", "score", "quality", "TTM", "f_score rule_of_40 operating_leverage"),
    Group(
        "profit",
        "leverage",
        "balance_sheet",
        "TTM",
        "net_debt net_debt_to_ebitda interest_coverage",
    ),
    Group(
        "capex",
        "intensity",
        "capex",
        "TTM",
        "capex_to_revenue capex_to_cfo capex_to_da capex_growth_less_revenue_growth",
    ),
    Group(
        "capex",
        "split",
        "capex",
        "TTM",
        "maintenance_capex_da growth_capex_da maintenance_capex_ppe growth_capex_ppe",
    ),
    Group("capex", "reinvest", "capex", "TTM", "reinvestment_rate roiic_3y self_funded_growth"),
    Group("capex", "wave", "capex", "TTM", "asset_life wave_margin_hit_3y"),
    Group(
        "capex",
        "allocate",
        "capex",
        "5Y",
        "alloc_capex alloc_acquisitions alloc_buybacks_net alloc_dividends alloc_debt_paydown "
        "alloc_cash_build alloc_other",
    ),
    Group(
        "value",
        "multiples",
        "valuation",
        "point",
        "pe forward_pe ev_sales ev_gross_profit ev_ebitda ev_fcf peg ev_sales_growth_adjusted",
    ),
    Group(
        "value",
        None,
        "valuation",
        "point",
        "wacc dcf_value dcf_upside implied_growth implied_margin epv_value residual_value "
        "prob_above_price",
    ),
]
EXPECTED = {name: group for group in GROUPS for name in group.names.split()}
UNITS = {
    "gross_margin": "ratio",
    "revenue_growth": "ratio",
    "roic": "ratio",
    "wacc": "ratio",
    "alloc_capex": "ratio",
    "net_debt": "USD",
    "maintenance_capex_da": "USD",
    "growth_capex_da": "USD",
    "maintenance_capex_ppe": "USD",
    "growth_capex_ppe": "USD",
    "dcf_value": "USD_per_share",
    "epv_value": "USD_per_share",
    "residual_value": "USD_per_share",
    "pe": "x",
    "ev_sales": "x",
    "asset_life": "years",
    "f_score": "score",
}


def test_specs_hold_the_closed_list_once():
    names = [spec.name for spec in JOINED]

    assert len(names) == 67
    assert sorted(names) == sorted(EXPECTED)


def test_specs_are_constant_tuples():
    assert all(isinstance(specs, tuple) for specs in SPECS.values())


def test_specs_hold_no_filed_line_item():
    assert not {spec.name for spec in JOINED} & {item.name for item in facts.list_metrics()}


def test_formula_ids_are_unique():
    assert len({spec.formula_id for spec in JOINED}) == len(JOINED)


def test_only_forward_pe_is_not_point_in_time():
    assert [spec.name for spec in JOINED if not spec.point_in_time] == ["forward_pe"]


@pytest.mark.parametrize("module", SPECS)
def test_spec_names_its_module_function_claim_type_and_period(module: str):
    for spec in SPECS[module]:
        group = EXPECTED[spec.name]
        assert (spec.module, spec.claim_type, spec.period) == (
            module,
            group.claim_type,
            group.period,
        )
        assert group.module == module
        assert group.function in (None, spec.function)
        assert re.fullmatch(rf"{module}\.{spec.name}\.v\d+", spec.formula_id)


def test_function_of_each_spec_exists_in_its_module():
    modules = {"profit": profit, "capex": capex, "value": value}

    for spec in JOINED:
        assert callable(getattr(modules[spec.module], spec.function))


def test_unit_is_a_card_unit():
    units = {spec.name: spec.unit for spec in JOINED}

    assert set(units.values()) <= {"ratio", "USD", "USD_per_share", "x", "years", "score"}
    assert {name: units[name] for name in UNITS} == UNITS


def test_each_spec_has_its_own_label_and_a_description():
    labels = {spec.name: spec.label for spec in JOINED}

    assert labels["gross_margin"] == "Gross margin"
    assert len(set(labels.values())) == len(JOINED)
    assert all(spec.label.strip() and spec.description.strip() for spec in JOINED)
