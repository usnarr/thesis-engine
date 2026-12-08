import datetime as dt
import hashlib
import tomllib
from importlib import resources

import pytest

from thesischeck import tagmap
from thesischeck.facts import Fact, FiscalPeriod, Unit, UnknownMetric, Value
from thesischeck.tagmap import SumEntry, TagEntry

START = dt.date(2024, 2, 1)
END = dt.date(2024, 4, 30)
FILED = dt.date(2024, 5, 20)

GROUPS = [
    (
        "income",
        "flow",
        "revenue cost_of_revenue gross_profit rd sga operating_income"
        " interest_expense pretax_income tax net_income",
    ),
    ("income", "per_share", "eps_diluted"),
    ("income", "average", "shares_diluted"),
    (
        "cash_flow",
        "flow",
        "cfo da sbc working_capital_change capex acquisitions buybacks"
        " dividends debt_issued debt_repaid",
    ),
    (
        "balance",
        "stock",
        "cash receivables inventory current_assets ppe_gross ppe_net goodwill total_assets"
        " payables deferred_revenue current_liabilities debt leases equity",
    ),
    ("other", "stock", "purchase_obligations remaining_performance_obligations"),
    ("other", "cover", "shares_outstanding"),
]
NAMES = [name for _, _, names in GROUPS for name in names.split()]


def fact(
    tag: str,
    value: float,
    *,
    known_at: dt.date = FILED,
    start: dt.date | None = START,
    end: dt.date = END,
    unit: Unit = "USD",
    fiscal_period: FiscalPeriod = "Q1",
) -> Fact:
    full_tag = tag if ":" in tag else f"us-gaap:{tag}"
    key = f"{full_tag}|{start}|{end}|{known_at}"
    return Fact(
        fact_id=hashlib.sha1(key.encode()).hexdigest()[:16],
        ticker="TEST",
        metric="any",
        value=value,
        unit=unit,
        period_start=start,
        period_end=end,
        fiscal_year=2025,
        fiscal_period=fiscal_period,
        form="10-Q",
        known_at=known_at,
        accession=f"0000000000-24-{known_at:%m%d}00",
        tag=full_tag,
    )


def instant(tag: str, value: float) -> Fact:
    return fact(tag, value, start=None)


def one(rows: list[Fact], metric: str) -> Value:
    values = tagmap.resolve(rows, metric)
    assert len(values) == 1
    return values[0]


class TestResolve:
    def test_returns_reported_value_when_first_revenue_tag_has_data(self):
        row = fact("RevenueFromContractWithCustomerExcludingAssessedTax", 100)

        value = one([row], "revenue")

        assert value.value == 100
        assert value.formula_id == "reported"
        assert value.warnings == []
        assert value.ids == [row.fact_id]
        assert value.known_at == FILED
        assert (value.period_start, value.period_end) == (START, END)
        assert value.period == "Q"
        assert value.fiscal_label == "FY2025Q1"
        assert value.unit == "USD"
        assert value.ticker == "TEST"

    def test_warns_fallback_2_when_only_sales_revenue_net_has_data(self):
        value = one([fact("SalesRevenueNet", 100)], "revenue")

        assert value.value == 100
        assert value.formula_id == "reported"
        assert value.warnings == ["fallback:2"]

    def test_takes_rank_0_without_warning_when_two_revenue_tags_agree(self):
        first = fact("RevenueFromContractWithCustomerExcludingAssessedTax", 100)

        value = one([first, fact("Revenues", 100)], "revenue")

        assert value.value == 100
        assert value.ids == [first.fact_id]
        assert value.warnings == []

    def test_warns_tag_conflict_when_revenue_tags_differ_by_4_percent(self):
        rows = [
            fact("RevenueFromContractWithCustomerExcludingAssessedTax", 100),
            fact("Revenues", 104),
        ]

        value = one(rows, "revenue")

        assert value.value == 100
        assert value.warnings == ["tag_conflict"]

    def test_gives_no_warning_when_revenue_tags_differ_by_0_4_percent(self):
        rows = [
            fact("RevenueFromContractWithCustomerExcludingAssessedTax", 100),
            fact("Revenues", 100.4),
        ]

        value = one(rows, "revenue")

        assert value.value == 100
        assert value.warnings == []

    def test_sums_revenue_minus_cost_when_gross_profit_tag_is_absent(self):
        rows = [
            fact("RevenueFromContractWithCustomerExcludingAssessedTax", 100),
            fact("CostOfRevenue", 35),
        ]

        value = one(rows, "gross_profit")

        assert value.value == 65
        assert value.formula_id == "sum:gross_profit:1"
        assert value.warnings == ["fallback:1"]
        assert sorted(value.ids) == sorted(row.fact_id for row in rows)

    def test_returns_none_with_missing_input_when_gross_profit_lacks_cost_of_revenue(self):
        value = one(
            [fact("RevenueFromContractWithCustomerExcludingAssessedTax", 100)], "gross_profit"
        )

        assert value.value is None
        assert value.warnings == ["missing_input:gross_profit"]
        assert value.ids == []
        assert value.known_at is None
        assert value.formula_id == "missing"
        assert value.period_end == END

    def test_assumes_zero_short_term_borrowings_when_debt_sum_lacks_it(self):
        rows = [instant("LongTermDebtNoncurrent", 800), instant("LongTermDebtCurrent", 50)]

        value = one(rows, "debt")

        assert value.value == 850
        assert value.formula_id == "sum:debt:1"
        assert "assumed_zero:us-gaap:ShortTermBorrowings" in value.warnings
        assert "fallback:1" in value.warnings
        assert value.period == "point"
        assert value.period_start is None

    def test_returns_none_with_missing_input_when_debt_has_only_current_part(self):
        value = one([instant("LongTermDebtCurrent", 50)], "debt")

        assert value.value is None
        assert value.warnings == ["missing_input:debt"]
        assert value.ids == []

    def test_adds_noncurrent_securities_when_cash_has_combined_tag(self):
        rows = [
            instant("CashCashEquivalentsAndShortTermInvestments", 300),
            instant("MarketableSecuritiesNoncurrent", 120),
        ]

        value = one(rows, "cash")

        assert value.value == 420
        assert value.formula_id == "sum:cash:0"
        assert value.warnings == []
        assert len(value.ids) == 2

    def test_falls_back_to_second_cash_sum_when_combined_tag_is_absent(self):
        rows = [
            instant("CashAndCashEquivalentsAtCarryingValue", 90),
            instant("MarketableSecuritiesCurrent", 200),
        ]

        value = one(rows, "cash")

        assert value.value == 290
        assert value.formula_id == "sum:cash:1"
        assert "fallback:1" in value.warnings
        assert sorted(w for w in value.warnings if w.startswith("assumed_zero:")) == [
            "assumed_zero:us-gaap:MarketableSecuritiesNoncurrent",
            "assumed_zero:us-gaap:ShortTermInvestments",
        ]

    def test_flips_sign_when_working_capital_tag_has_data(self):
        value = one([fact("IncreaseDecreaseInOperatingCapital", 12)], "working_capital_change")

        assert value.value == -12
        assert value.formula_id == "reported"

    def test_returns_capex_as_positive_when_ppe_payment_has_data(self):
        value = one([fact("PaymentsToAcquirePropertyPlantAndEquipment", 40)], "capex")

        assert value.value == 40

    @pytest.mark.parametrize("newest_first", [False, True])
    def test_takes_newest_known_at_when_one_tag_has_two_vintages(self, newest_first: bool):
        tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
        old = fact(tag, 120, known_at=dt.date(2024, 8, 20))
        new = fact(tag, 118, known_at=dt.date(2025, 8, 20))

        value = one([new, old] if newest_first else [old, new], "revenue")

        assert value.value == 118
        assert value.known_at == dt.date(2025, 8, 20)
        assert value.ids == [new.fact_id]

    def test_drops_nested_fallback_when_metric_part_uses_a_fallback_tag(self):
        rows = [fact("SalesRevenueNet", 100), fact("CostOfRevenue", 35)]

        value = one(rows, "gross_profit")

        assert value.value == 65
        assert value.warnings == ["fallback:1"]

    def test_takes_max_known_at_of_parts_when_sum_resolves(self):
        rows = [
            fact("RevenueFromContractWithCustomerExcludingAssessedTax", 100),
            fact("CostOfRevenue", 35, known_at=dt.date(2025, 3, 10)),
        ]

        value = one(rows, "gross_profit")

        assert value.known_at == dt.date(2025, 3, 10)

    def test_returns_one_value_per_period_oldest_first_when_rows_span_two_periods(self):
        tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
        later = fact(tag, 120, start=dt.date(2024, 5, 1), end=dt.date(2024, 7, 31))
        year = fact(tag, 500, start=START, end=dt.date(2025, 1, 31), fiscal_period="FY")

        values = tagmap.resolve([year, later, fact(tag, 100)], "revenue")

        assert [v.value for v in values] == [100, 120, 500]
        assert [v.period for v in values] == ["Q", "Q", "FY"]

    def test_returns_no_value_when_rows_hold_no_tag_of_the_metric(self):
        rows = [fact("RevenueFromContractWithCustomerExcludingAssessedTax", 100)]

        assert tagmap.resolve(rows, "cost_of_revenue") == []

    def test_keeps_the_unit_of_the_metric_when_resolving_eps(self):
        row = fact("EarningsPerShareDiluted", 2.45, unit="USD/shares")

        value = one([row], "eps_diluted")

        assert value.value == 2.45
        assert value.unit == "USD/shares"

    def test_raises_unknown_metric_when_metric_is_not_mapped(self):
        with pytest.raises(UnknownMetric):
            tagmap.resolve([], "ebitda")


class TestMap:
    def test_has_label_statement_kind_unit_and_entries_when_reading_each_metric(self):
        raw = tomllib.loads(
            resources.files("thesischeck").joinpath("tagmap.toml").read_text(encoding="utf-8")
        )

        for name, table in raw.items():
            assert {"label", "statement", "kind", "unit"} <= set(table), name
            assert table["label"], name
            assert table["entries"], name

    def test_names_defined_metric_when_sum_has_metric_part(self):
        metrics = tagmap.load_map()

        parts = [
            term.metric
            for entry in metrics.values()
            for item in entry.entries
            if isinstance(item, SumEntry)
            for term in item.sum
            if term.metric is not None
        ]

        assert parts
        assert set(parts) <= set(metrics)

    def test_has_no_cycle_when_following_metric_parts(self):
        metrics = tagmap.load_map()

        def reach(name: str, path: tuple[str, ...]) -> None:
            assert name not in path, path
            for item in metrics[name].entries:
                if isinstance(item, SumEntry):
                    for term in item.sum:
                        if term.metric is not None:
                            reach(term.metric, (*path, name))

        for name in metrics:
            reach(name, ())

    def test_maps_each_tag_to_one_metric_when_reading_the_map(self):
        owners: dict[str, set[str]] = {}
        for name, entry in tagmap.load_map().items():
            for item in entry.entries:
                tags = [item.tag] if isinstance(item, TagEntry) else [t.tag for t in item.sum]
                for tag in tags:
                    if tag is not None:
                        owners.setdefault(tag, set()).add(name)

        assert {tag: names for tag, names in owners.items() if len(names) > 1} == {}
        assert all(tag.startswith(("us-gaap:", "dei:")) for tag in owners)

    def test_matches_statement_and_kind_when_reading_each_metric(self):
        metrics = tagmap.load_map()

        for statement, kind, names in GROUPS:
            for name in names.split():
                assert metrics[name].kind == kind, name
                assert metrics[name].statement == statement, name

    def test_uses_share_units_when_metric_counts_shares(self):
        metrics = tagmap.load_map()

        special = {"eps_diluted", "shares_diluted", "shares_outstanding"}

        assert metrics["eps_diluted"].unit == "USD/shares"
        assert metrics["shares_diluted"].unit == "shares"
        assert metrics["shares_outstanding"].unit == "shares"
        assert {m.unit for n, m in metrics.items() if n not in special} == {"USD"}

    def test_returns_39_defs_in_order_when_listing_defs(self):
        defs = tagmap.list_defs()

        assert len(defs) == 39
        assert [d.name for d in defs] == NAMES


class TestParse:
    def test_raises_when_metric_parts_form_a_cycle(self):
        raw = {
            "a": entry_table([{"sum": [{"metric": "b"}]}]),
            "b": entry_table([{"sum": [{"metric": "a"}]}]),
        }

        with pytest.raises(ValueError, match="cycle"):
            tagmap._parse(raw)

    def test_raises_when_sum_names_an_undefined_metric(self):
        raw = {"a": entry_table([{"sum": [{"metric": "nope"}]}])}

        with pytest.raises(ValueError, match="nope"):
            tagmap._parse(raw)

    def test_raises_when_metric_has_no_entry(self):
        with pytest.raises(ValueError, match="no entry"):
            tagmap._parse({"a": entry_table([])})

    def test_raises_when_sum_has_only_optional_parts(self):
        raw = {"a": entry_table([{"sum": [{"tag": "us-gaap:X", "optional": True}]}])}

        with pytest.raises(ValueError, match="required"):
            tagmap._parse(raw)

    def test_raises_when_one_tag_is_in_two_metrics(self):
        raw = {
            "a": entry_table([{"tag": "us-gaap:X"}]),
            "b": entry_table([{"tag": "us-gaap:X"}]),
        }

        with pytest.raises(ValueError, match="us-gaap:X"):
            tagmap._parse(raw)

    def test_raises_when_entry_has_an_unknown_key(self):
        raw = {"a": entry_table([{"sum": [{"tag": "us-gaap:X", "optinal": True}]}])}

        with pytest.raises(ValueError, match="optinal"):
            tagmap._parse(raw)


def entry_table(entries: list[dict[str, object]]) -> dict[str, object]:
    return {"label": "A", "statement": "income", "kind": "flow", "unit": "USD", "entries": entries}
