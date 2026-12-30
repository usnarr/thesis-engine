import datetime as dt
from collections.abc import Mapping

import pytest

from thesischeck import capex, metrics, profit
from thesischeck.config import CardConfig

from .acme import make_acme, make_fact_id, replace_quarter

Changes = Mapping[str, Mapping[str, float | None]]


def drop(*names: str) -> Changes:
    return {name: {"T": None} for name in names}


class TestTaxRate:
    @pytest.mark.parametrize(
        ("tax", "pretax", "expected", "warnings"),
        [
            (58, 290, 0.20, []),
            (35, 100, 0.35, []),
            (0, 100, 0.0, []),
            (58, 100, 0.35, ["tax_rate_bounded"]),
            (-10, 100, 0.0, ["tax_rate_bounded"]),
            (58, -50, 0.21, ["tax_rate_statutory"]),
            (58, 0, 0.21, ["tax_rate_statutory"]),
        ],
    )
    def test_clips_the_rate_and_uses_the_statutory_rate_on_a_loss(
        self, card_cfg: CardConfig, tax: float, pretax: float, expected: float, warnings: list[str]
    ):
        inputs = make_acme({"tax": {"T": tax}, "pretax_income": {"T": pretax}})

        metric = profit.tax_rate(inputs, cfg=card_cfg)

        assert metric.value == pytest.approx(expected, rel=1e-6)
        assert (metric.status, metric.warnings) == ("ok", warnings)

    def test_uses_the_statutory_rate_when_pretax_income_is_missing(self, card_cfg: CardConfig):
        metric = profit.tax_rate(make_acme(drop("pretax_income")), cfg=card_cfg)

        assert (metric.value, metric.status) == (0.21, "ok")
        assert "tax_rate_statutory" in metric.warnings

    def test_is_unknown_when_tax_is_missing_on_a_profit(self, card_cfg: CardConfig):
        metric = profit.tax_rate(make_acme(drop("tax")), cfg=card_cfg)

        assert (metric.value, metric.status) == (None, "unknown")
        assert "missing:tax" in metric.warnings
        assert "tax_rate_statutory" not in metric.warnings

    def test_reads_its_rates_from_the_config(self, card_cfg: CardConfig):
        cfg = card_cfg.model_copy(update={"tax_min": 0.1, "tax_max": 0.3, "tax_statutory": 0.25})

        def get_rate(tax: float, pretax: float) -> float | None:
            inputs = make_acme({"tax": {"T": tax}, "pretax_income": {"T": pretax}})
            return profit.tax_rate(inputs, cfg=cfg).value

        assert (get_rate(5, 100), get_rate(58, 100), get_rate(5, -50)) == (0.1, 0.3, 0.25)

    def test_reads_the_year_at_back(self, card_cfg: CardConfig):
        inputs = make_acme({"tax": {"T-1": 57}})

        assert profit.tax_rate(inputs, 4, cfg=card_cfg).value == pytest.approx(0.3, rel=1e-6)


class TestNopat:
    @pytest.mark.parametrize(("back", "expected"), [(0, 240), (12, 80)])
    def test_is_operating_income_after_tax(
        self, acme: metrics.Inputs, card_cfg: CardConfig, back: int, expected: float
    ):
        metric = profit.nopat(acme, back, cfg=card_cfg)

        assert metric.value == pytest.approx(expected, rel=1e-6)
        assert (metric.name, metric.unit, metric.status) == ("nopat", "USD", "ok")

    def test_is_unknown_when_operating_income_is_missing(self, card_cfg: CardConfig):
        metric = profit.nopat(make_acme(drop("operating_income")), cfg=card_cfg)

        assert (metric.value, metric.status) == (None, "unknown")
        assert "missing:operating_income" in metric.warnings

    def test_names_the_tax_rate_when_the_tax_rate_is_unknown(self, card_cfg: CardConfig):
        metric = profit.nopat(make_acme(drop("tax")), cfg=card_cfg)

        assert (metric.value, metric.status) == (None, "unknown")
        assert "upstream:tax_rate" in metric.warnings


class TestInvestedCapital:
    @pytest.mark.parametrize(("back", "expected"), [(0, 900), (4, 750), (12, 500)])
    def test_is_debt_leases_and_equity_less_cash(
        self, acme: metrics.Inputs, back: int, expected: float
    ):
        metric = profit.invested_capital(acme, back)

        assert metric.value == pytest.approx(expected, rel=1e-6)
        assert (metric.name, metric.unit) == ("invested_capital", "USD")
        assert (metric.status, metric.warnings) == ("ok", [])

    def test_counts_missing_leases_as_zero_with_a_warning(self):
        metric = profit.invested_capital(make_acme(drop("leases")))

        assert (metric.value, metric.status) == (850, "ok")
        assert "leases_missing" in metric.warnings

    @pytest.mark.parametrize("name", ["debt", "equity", "cash"])
    def test_is_unknown_when_another_part_is_missing(self, name: str):
        metric = profit.invested_capital(make_acme(drop(name)))

        assert (metric.value, metric.status) == (None, "unknown")
        assert f"missing:{name}" in metric.warnings


class TestRoic:
    def test_divides_nopat_by_the_average_invested_capital(
        self, acme: metrics.Inputs, card_cfg: CardConfig
    ):
        metric = profit.roic(acme, cfg=card_cfg)

        assert metric.value == pytest.approx(240 / 825, rel=1e-6)
        assert (metric.name, metric.status, metric.warnings) == ("roic", "ok", [])
        assert metric.formula_id == next(s.formula_id for s in profit.SPECS if s.name == "roic")

    def test_carries_the_facts_dates_and_period_of_its_inputs(
        self, acme: metrics.Inputs, card_cfg: CardConfig
    ):
        metric = profit.roic(acme, cfg=card_cfg)

        flows = [
            make_fact_id(name, f"FY2024Q{index}")
            for name in ("operating_income", "tax", "pretax_income")
            for index in range(1, 5)
        ]
        points = [
            make_fact_id(name, label)
            for name in ("debt", "leases", "equity", "cash")
            for label in ("FY2024Q4", "FY2023Q4")
        ]
        assert sorted(metric.inputs) == sorted(flows + points)
        assert metric.known_at == dt.date(2025, 2, 20)
        assert metric.period_end == dt.date(2024, 12, 31)

    @pytest.mark.parametrize(
        ("name", "back"), [("operating_income", 2), ("pretax_income", 0), ("equity", 4)]
    )
    def test_carries_a_warning_of_an_input(
        self, acme: metrics.Inputs, card_cfg: CardConfig, name: str, back: int
    ):
        inputs = replace_quarter(acme, name, back, warnings=["fallback:1"])

        metric = profit.roic(inputs, cfg=card_cfg)

        assert metric.value == pytest.approx(240 / 825, rel=1e-6)
        assert metric.warnings == ["fallback:1"]

    def test_is_not_meaningful_when_average_invested_capital_is_negative(
        self, card_cfg: CardConfig
    ):
        metric = profit.roic(make_acme({"equity": {"T": -2000}}), cfg=card_cfg)

        assert (metric.value, metric.status) == (None, "not_meaningful")
        assert "negative_denominator" in metric.warnings

    @pytest.mark.parametrize("year", ["T", "T-1"])
    def test_is_unknown_when_invested_capital_is_unknown(self, card_cfg: CardConfig, year: str):
        metric = profit.roic(make_acme({"equity": {year: None}}), cfg=card_cfg)

        assert (metric.value, metric.status) == (None, "unknown")
        assert "upstream:invested_capital" in metric.warnings


class TestProjectDa:
    @pytest.mark.parametrize(
        ("ppe_net", "capex_now", "plan", "expected"),
        [
            (250, 100, [120, 144, 172.8], [61.666667, 76.666667, 95.666667]),
            (150, 50, [50, 50, 50], [50, 50, 50]),
        ],
    )
    def test_adds_new_capex_to_the_fading_legacy_base(
        self, ppe_net: float, capex_now: float, plan: list[float], expected: list[float]
    ):
        found = capex.project_da(50, 300, ppe_net, capex_now, plan)

        assert found == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize(
        ("ppe_gross", "expected"),
        [
            (100, [25 + 10 / 2, 30 / 2, 50 / 2, 70 / 2]),
            (125, [25 + 10 / 2.5, 30 / 2.5, 50 / 2.5, 70 / 2.5]),
        ],
    )
    def test_drops_capex_older_than_the_asset_life(self, ppe_gross: float, expected: list[float]):
        found = capex.project_da(50, ppe_gross, 50, 10, [20, 30, 40, 50])

        assert found == pytest.approx(expected, rel=1e-6)
