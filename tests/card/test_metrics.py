import datetime as dt

import pytest

from thesischeck import facts, metrics, profit, value
from thesischeck.config import CardConfig

from .acme import AS_OF, DATA_DATE, QUARTER_COUNT, TABLE, make_acme, replace_quarter

KINDS = {definition.name: definition.kind for definition in facts.list_metrics()}
POINT_METRICS = [name for name in TABLE if KINDS[name] not in ("flow", "per_share")]
ROIC = next(spec for spec in profit.SPECS if spec.name == "roic")
PE = next(spec for spec in value.SPECS if spec.name == "pe")


def get_quarter(inputs: metrics.Inputs, metric: str, back: int = 0) -> facts.Value:
    found = inputs.q(metric, back)
    assert found is not None
    return found


def get_ttm(inputs: metrics.Inputs, metric: str, back: int = 0) -> facts.Value:
    found = inputs.ttm(metric, back)
    assert found is not None
    return found


class TestInputs:
    @pytest.mark.parametrize(
        ("back", "expected", "label"),
        [(0, 250, "FY2024Q4"), (3, 250, "FY2024Q1"), (4, 200, "FY2023Q4"), (23, 100, "FY2019Q1")],
    )
    def test_q_counts_back_from_the_latest_quarter(
        self, acme: metrics.Inputs, back: int, expected: float, label: str
    ):
        quarter = get_quarter(acme, "revenue", back)

        assert (quarter.value, quarter.fiscal_label) == (expected, label)

    def test_q_and_ttm_are_none_when_back_is_beyond_the_grid(self, acme: metrics.Inputs):
        assert acme.q("revenue", QUARTER_COUNT) is None
        assert acme.ttm("revenue", QUARTER_COUNT) is None

    @pytest.mark.parametrize(
        ("metric", "back", "expected"),
        [
            ("revenue", 0, 1000),
            ("revenue", 1, 950),
            ("revenue", 4, 800),
            ("eps_diluted", 0, 2.32),
        ],
    )
    def test_ttm_sums_four_quarters_when_metric_is_a_flow_or_per_share(
        self, acme: metrics.Inputs, metric: str, back: int, expected: float
    ):
        assert get_ttm(acme, metric, back).value == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("metric", POINT_METRICS)
    def test_ttm_equals_the_quarter_when_metric_is_not_summed(
        self, acme: metrics.Inputs, metric: str
    ):
        for back, year in ((0, -1), (4, -2)):
            assert get_ttm(acme, metric, back).value == TABLE[metric][year]
            assert get_quarter(acme, metric, back).value == TABLE[metric][year]

    @pytest.mark.parametrize("back", range(4))
    def test_ttm_has_no_value_when_a_quarter_of_the_year_is_a_gap(
        self, acme: metrics.Inputs, back: int
    ):
        gap = replace_quarter(acme, "revenue", back, value=None, known_at=None, ids=[])

        assert get_ttm(gap, "revenue").value is None

    def test_ttm_keeps_its_value_when_the_gap_is_before_the_year(self, acme: metrics.Inputs):
        gap = replace_quarter(acme, "revenue", 4, value=None, known_at=None, ids=[])

        assert get_ttm(gap, "revenue").value == 1000

    def test_avg_is_the_mean_of_the_two_year_ends(self, acme: metrics.Inputs):
        assert acme.avg("total_assets") == 1200
        assert acme.avg("total_assets", 4) == 1050

    def test_avg_reads_the_quarter_one_year_earlier(self, acme: metrics.Inputs):
        changed = replace_quarter(acme, "total_assets", 4, value=900)

        assert changed.avg("total_assets") == 1100

    @pytest.mark.parametrize("back", [0, 4])
    def test_avg_is_none_when_one_end_has_no_value(self, acme: metrics.Inputs, back: int):
        gap = replace_quarter(acme, "total_assets", back, value=None, known_at=None, ids=[])

        assert gap.avg("total_assets") is None

    def test_avg_is_none_when_the_earlier_end_is_beyond_the_grid(self, acme: metrics.Inputs):
        assert acme.avg("revenue", QUARTER_COUNT - 5) == 106.25
        assert acme.avg("revenue", QUARTER_COUNT - 4) is None


class TestDivide:
    @pytest.mark.parametrize(
        ("num", "den", "tiny_ref", "expected"),
        [
            (600, 1000, None, (0.6, "ok", [])),
            (0, 5, None, (0.0, "ok", [])),
            (5, 0, None, (None, "not_meaningful", ["zero_denominator"])),
            (320, -50, None, (None, "not_meaningful", ["negative_denominator"])),
            (100, 5, None, (20.0, "ok", [])),
            (100, 5, 1000, (None, "not_meaningful", ["tiny_base"])),
            (100, 9.99, 1000, (None, "not_meaningful", ["tiny_base"])),
            (100, 10, 1000, (10.0, "ok", [])),
        ],
    )
    def test_returns_value_status_and_warnings(
        self,
        card_cfg: CardConfig,
        num: float,
        den: float,
        tiny_ref: float | None,
        expected: tuple[float | None, str, list[str]],
    ):
        assert metrics.divide(num, den, tiny_ref=tiny_ref, cfg=card_cfg) == expected

    @pytest.mark.parametrize(("num", "den"), [(None, 1000), (600, None), (None, None), (None, 0)])
    def test_is_unknown_when_an_input_is_missing(
        self, card_cfg: CardConfig, num: float | None, den: float | None
    ):
        found, status, _ = metrics.divide(num, den, cfg=card_cfg)

        assert (found, status) == (None, "unknown")

    def test_reads_the_tiny_base_from_the_config(self, card_cfg: CardConfig):
        cfg = card_cfg.model_copy(update={"tiny_base": 0.001})

        assert metrics.divide(100, 5, tiny_ref=1000, cfg=cfg) == (20.0, "ok", [])


class TestGrow:
    @pytest.mark.parametrize(("then", "years"), [(800, 1.0), (512, 3.0)])
    def test_returns_the_yearly_growth(self, then: float, years: float):
        found, status, warnings = metrics.grow(1000, then, years)

        assert found == pytest.approx(0.25, rel=1e-6)
        assert (status, warnings) == ("ok", [])

    def test_counts_one_year_when_years_is_left_out(self):
        assert metrics.grow(1000, 800)[0] == pytest.approx(0.25, rel=1e-6)

    @pytest.mark.parametrize(("now", "then"), [(30, -20), (-20, 30), (30, 0), (-20, -30)])
    @pytest.mark.parametrize("years", [1.0, 3.0])
    def test_is_not_meaningful_when_the_base_or_the_sign_is_wrong(
        self, now: float, then: float, years: float
    ):
        assert metrics.grow(now, then, years) == (None, "not_meaningful", ["sign_flip"])

    @pytest.mark.parametrize(("now", "then"), [(None, 800), (1000, None)])
    def test_is_unknown_when_an_input_is_missing(self, now: float | None, then: float | None):
        found, status, _ = metrics.grow(now, then)

        assert (found, status) == (None, "unknown")


class TestPercentile:
    @pytest.mark.parametrize(("x", "expected"), [(9, 0.0), (10, 0.2), (15, 0.6), (25, 1.0)])
    def test_counts_the_values_up_to_and_including_x(self, x: float, expected: float):
        assert metrics.percentile([10, 12, 15, 20, 25], x) == pytest.approx(expected, rel=1e-6)

    def test_is_none_when_history_is_empty(self):
        assert metrics.percentile([], 15) is None


class TestSlope:
    def test_is_the_least_squares_slope(self):
        assert metrics.slope([0, 1, 2], [1, 3, 2]) == pytest.approx(0.5, rel=1e-6)

    def test_is_the_slope_of_the_line_when_points_lie_on_it(self):
        xs = [-4.75 + 0.25 * step for step in range(20)]

        assert metrics.slope(xs, [0.30 + 0.02 * x for x in xs]) == pytest.approx(0.02, rel=1e-6)

    def test_needs_two_points(self):
        assert metrics.slope([], []) is None
        assert metrics.slope([1], [2]) is None
        assert metrics.slope([1, 2], [2, 5]) == pytest.approx(3, rel=1e-6)


class TestMake:
    @pytest.mark.parametrize(
        ("as_of", "expected"),
        [(AS_OF, "m:ACME:roic:2025-03-10"), (None, "m:ACME:roic:2025-02-20")],
    )
    def test_metric_id_dates_with_as_of_else_with_the_data_date(
        self, acme: metrics.Inputs, as_of: dt.date | None, expected: str
    ):
        inputs = acme.model_copy(update={"as_of": as_of})

        metric = metrics.make(inputs, ROIC, 0.29, "ok", [], [get_quarter(acme, "debt")])

        assert metric.metric_id == expected
        assert metric.as_of == (as_of or DATA_DATE)

    def test_copies_the_result_and_the_spec(self, acme: metrics.Inputs):
        metric = metrics.make(acme, ROIC, 0.29, "ok", [], [get_quarter(acme, "debt")])

        assert (metric.value, metric.status, metric.warnings) == (0.29, "ok", [])
        assert (metric.ticker, metric.name, metric.unit, metric.period, metric.formula_id) == (
            "ACME",
            "roic",
            ROIC.unit,
            ROIC.period,
            ROIC.formula_id,
        )

    def test_keeps_the_status_and_warning_of_the_caller(self, acme: metrics.Inputs):
        metric = metrics.make(
            acme,
            ROIC,
            None,
            "not_meaningful",
            ["zero_denominator"],
            [get_quarter(acme, "debt")],
        )

        assert (metric.value, metric.status) == (None, "not_meaningful")
        assert metric.warnings == ["zero_denominator"]

    def test_joins_fact_ids_without_repeats(self, acme: metrics.Inputs, card_cfg: CardConfig):
        debt, revenue = get_quarter(acme, "debt"), get_ttm(acme, "revenue")
        tax_rate = profit.tax_rate(acme, cfg=card_cfg)

        metric = metrics.make(acme, ROIC, 1.0, "ok", [], [debt, revenue, tax_rate, debt])

        assert len(tax_rate.inputs) == 8
        assert sorted(metric.inputs) == sorted([*debt.ids, *revenue.ids, *tax_rate.inputs])

    def test_joins_warnings_without_repeats(self, acme: metrics.Inputs):
        debt = get_quarter(acme, "debt").model_copy(update={"warnings": ["fallback:1"]})
        cash = get_quarter(acme, "cash").model_copy(update={"warnings": ["fallback:1", "late"]})
        upstream = metrics.make(acme, ROIC, 1.0, "ok", ["leases_missing"], [debt])

        metric = metrics.make(acme, ROIC, 1.0, "ok", ["own"], [debt, cash, upstream])

        assert sorted(metric.warnings) == ["fallback:1", "late", "leases_missing", "own"]

    def test_takes_the_latest_known_at(self, acme: metrics.Inputs):
        used = [get_quarter(acme, "debt", back) for back in (8, 4, 12)]

        metric = metrics.make(acme, ROIC, 1.0, "ok", [], used)

        assert metric.known_at == dt.date(2024, 2, 20)

    def test_takes_the_known_at_of_a_used_metric(self, acme: metrics.Inputs):
        upstream = metrics.make(acme, ROIC, 1.0, "ok", [], [get_quarter(acme, "debt")])

        metric = metrics.make(acme, ROIC, 1.0, "ok", [], [get_quarter(acme, "debt", 4), upstream])

        assert metric.known_at == DATA_DATE

    @pytest.mark.parametrize("position", range(3))
    def test_is_unknown_when_a_used_input_is_none(self, acme: metrics.Inputs, position: int):
        used: list[facts.Value | metrics.Metric | None] = [
            get_quarter(acme, "debt"),
            get_quarter(acme, "cash"),
        ]
        used.insert(position, None)

        metric = metrics.make(acme, ROIC, 1.0, "ok", ["missing:equity"], used)

        assert (metric.value, metric.status) == (None, "unknown")
        assert metric.warnings == ["missing:equity"]

    def test_names_the_fact_when_a_used_value_is_empty(self, acme: metrics.Inputs):
        gap = replace_quarter(acme, "cash", 0, value=None, known_at=None, ids=[], warnings=[])
        used = [get_quarter(gap, "debt"), get_quarter(gap, "cash")]

        metric = metrics.make(gap, ROIC, 1.0, "ok", [], used)

        assert (metric.value, metric.status) == (None, "unknown")
        assert metric.warnings == ["missing:cash"]

    @pytest.mark.parametrize(
        ("spec", "price_date", "expected"),
        [
            (PE, dt.date(2025, 3, 7), dt.date(2025, 3, 7)),
            (PE, dt.date(2025, 2, 3), DATA_DATE),
            (ROIC, dt.date(2025, 3, 7), DATA_DATE),
        ],
    )
    def test_counts_the_price_date_only_for_a_valuation_metric(
        self,
        acme: metrics.Inputs,
        spec: metrics.MetricSpec,
        price_date: dt.date,
        expected: dt.date,
    ):
        assert acme.market is not None
        market = acme.market.model_copy(update={"price_date": price_date})
        inputs = acme.model_copy(update={"market": market})

        metric = metrics.make(inputs, spec, 1.0, "ok", [], [get_ttm(acme, "eps_diluted")])

        assert metric.known_at == expected

    def test_builds_a_valuation_metric_when_market_is_none(self, acme: metrics.Inputs):
        inputs = acme.model_copy(update={"market": None})

        metric = metrics.make(
            inputs, PE, None, "unknown", ["missing:price"], [get_ttm(acme, "eps_diluted")]
        )

        assert (metric.status, metric.known_at) == ("unknown", DATA_DATE)


def test_changes_apply_to_one_year_of_the_table():
    changed = make_acme({"cash": {"T": 0}})

    assert get_quarter(changed, "cash").value == 0
    assert get_quarter(changed, "cash", 4).value == 150
