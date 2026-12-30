import pytest

from thesischeck import capex, profit
from thesischeck.config import CardConfig

from .acme import DATA_DATE, make_acme, make_fact_id


def test_tax_rate_on_a_loss_carries_the_pretax_facts_and_their_date(card_cfg: CardConfig):
    metric = profit.tax_rate(make_acme({"pretax_income": {"T": -50}}), cfg=card_cfg)

    assert metric.inputs == [
        make_fact_id("pretax_income", f"FY2024Q{index}") for index in range(1, 5)
    ]
    assert metric.known_at == DATA_DATE


def test_tax_rate_passes_the_warnings_of_missing_pretax_income_on(card_cfg: CardConfig):
    inputs = make_acme({"pretax_income": {"T": None}})
    pretax = inputs.ttm("pretax_income")
    assert pretax is not None

    metric = profit.tax_rate(inputs, cfg=card_cfg)

    assert "missing_quarter:FY2024Q4" in pretax.warnings
    assert metric.warnings == ["tax_rate_statutory", *pretax.warnings]


def test_invested_capital_passes_the_warnings_of_missing_leases_on():
    metric = profit.invested_capital(make_acme({"leases": {"T": None}}))

    assert metric.warnings == ["leases_missing", "missing_input:leases"]


def test_legacy_da_over_its_span_sums_to_net_ppe_less_half_a_year_of_da():
    legacy = capex.project_da(50, 300, 250, 0, [0] * 12)

    assert sum(legacy) == pytest.approx(250 - 50 / 2, rel=1e-6)
    assert legacy[9:] == pytest.approx([0, 0, 0], abs=1e-9)
