import datetime as dt
from typing import Any

import pytest
from pydantic import ValidationError
from rows import RESTATED, TAGS, TEST_LINES, build_rows

from thesischeck import periods
from thesischeck.facts import Kind, NotLoaded, Value

D = dt.date
KINDS: dict[str, Kind] = {
    "revenue": "flow",
    "cfo": "flow",
    "net_income": "flow",
    "eps_diluted": "per_share",
    "shares_diluted": "average",
}


def build_test_rows() -> list[dict[str, Any]]:
    return build_rows(TEST_LINES)


def restate(rows: list[dict[str, Any]], value: float) -> list[dict[str, Any]]:
    """Add Q2 FY2025 revenue again as a comparative in the Q2 FY2026 10-Q, with a new value."""
    return [*rows, *build_rows([RESTATED._replace(value=value)])]


def get_windows(rows: list[dict[str, Any]] | None = None) -> list[periods.Window]:
    rows = build_test_rows() if rows is None else rows
    return periods.find_windows(
        [
            periods.Row.model_validate(
                {
                    **row,
                    "tag": TAGS[row["metric"]],
                    "value": row["val"],
                    "accession": row["accn"],
                }
            )
            for row in rows
        ]
    )


def make_row(
    start: dt.date,
    end: dt.date,
    *,
    fy: int,
    filed: dt.date,
    form: str = "10-K",
    fp: str = "FY",
) -> periods.Row:
    return periods.Row(
        tag=TAGS["revenue"],
        unit="USD",
        start=start,
        end=end,
        value=100.0,
        accession=f"filed-{filed}",
        form=form,
        fp=fp,
        fy=fy,
        filed=filed,
    )


def make_fact_id(row: dict[str, Any]) -> str:
    return f"{row['metric']}|{row['start']}|{row['end']}|{row['accn']}"


def get_values(metric: str, day: dt.date, rows: list[dict[str, Any]] | None = None) -> list[Value]:
    """Return the reported values of `metric` visible at `day`, the newest per period."""
    rows = build_test_rows() if rows is None else rows
    windows = get_windows(rows)
    newest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if row["metric"] == metric and D.fromisoformat(row["filed"]) <= day:
            newest[(row["start"], row["end"])] = row
    values = []
    for row in newest.values():
        start, end = D.fromisoformat(row["start"]), D.fromisoformat(row["end"])
        found = periods.label(start, end, windows)
        assert found is not None
        year, period = found
        values.append(
            Value(
                ticker="TEST",
                metric=metric,
                value=row["val"],
                unit=row["unit"],
                period="FY" if period == "FY" else "Q",
                period_start=start,
                period_end=end,
                fiscal_year=year,
                fiscal_period=period,
                fiscal_label=periods.make_label(year, period),
                known_at=D.fromisoformat(row["filed"]),
                formula_id="reported",
                ids=[make_fact_id(row)],
            )
        )
    return values


def get_quarters(
    metric: str, day: dt.date, rows: list[dict[str, Any]] | None = None
) -> list[Value]:
    return periods.derive_quarters(get_values(metric, day, rows), KINDS[metric])


def find_quarter(quarters: list[Value], label: str) -> Value:
    return next(q for q in quarters if q.fiscal_label == label)


def get_ttm(metric: str, day: dt.date, rows: list[dict[str, Any]] | None = None) -> Value:
    return periods.sum_ttm(get_quarters(metric, day, rows), KINDS[metric])


def drop_rows(metric: str, *spans: tuple[str, str]) -> list[dict[str, Any]]:
    return [
        row
        for row in build_test_rows()
        if not (row["metric"] == metric and (row["start"], row["end"]) in spans)
    ]


def make_point(end: dt.date, value: float, year: int, period: str, known_at: dt.date) -> Value:
    return Value.model_validate(
        {
            "ticker": "TEST",
            "metric": "cash",
            "value": value,
            "unit": "USD",
            "period": "point",
            "period_end": end,
            "fiscal_year": year,
            "fiscal_period": period,
            "fiscal_label": periods.make_label(year, period),
            "known_at": known_at,
            "formula_id": "reported",
            "ids": [f"cash|{end}"],
        }
    )


ALL = D(2025, 3, 10)


class TestLabel:
    @pytest.mark.parametrize(
        ("start", "end", "expected"),
        [
            (D(2024, 2, 1), D(2024, 4, 30), (2025, "Q1")),
            (D(2024, 2, 1), D(2024, 7, 31), (2025, "H1")),
            (D(2024, 2, 1), D(2024, 10, 31), (2025, "M9")),
            (D(2024, 2, 1), D(2025, 1, 31), (2025, "FY")),
        ],
    )
    def test_labels_year_to_date_period_when_row_starts_at_year_start(
        self, start: dt.date, end: dt.date, expected: tuple[int, str]
    ):
        assert periods.label(start, end, get_windows()) == expected

    def test_labels_q2_when_row_is_one_discrete_quarter(self):
        assert periods.label(D(2024, 5, 1), D(2024, 7, 31), get_windows()) == (2025, "Q2")

    def test_labels_q4_when_row_is_the_last_discrete_quarter(self):
        assert periods.label(D(2024, 11, 1), D(2025, 1, 31), get_windows()) == (2025, "Q4")

    @pytest.mark.parametrize(
        ("start", "end"),
        [(D(2024, 8, 2), D(2024, 10, 31)), (D(2024, 8, 1), D(2024, 11, 2))],
    )
    def test_labels_q3_when_a_date_is_within_three_days_of_the_quarter(
        self, start: dt.date, end: dt.date
    ):
        assert periods.label(start, end, get_windows()) == (2025, "Q3")

    @pytest.mark.parametrize("end", [D(2024, 3, 22), D(2024, 6, 25), D(2024, 9, 20)])
    def test_returns_none_when_year_to_date_row_ends_before_its_quarter_could(self, end: dt.date):
        assert periods.label(D(2024, 2, 1), end, get_windows()) is None

    def test_labels_fy_when_instant_is_at_year_end(self):
        assert periods.label(None, D(2025, 1, 31), get_windows()) == (2025, "FY")

    def test_labels_quarter_when_instant_is_at_quarter_end(self):
        assert periods.label(None, D(2024, 7, 31), get_windows()) == (2025, "Q2")

    def test_labels_prior_fy_when_instant_is_the_day_before_the_first_year(self):
        assert periods.label(None, D(2023, 1, 31), get_windows()) == (2023, "FY")

    def test_returns_none_when_row_matches_no_period(self):
        assert periods.label(D(2024, 3, 15), D(2024, 9, 20), get_windows()) is None

    def test_labels_open_year_q1_when_no_window_exists_yet(self):
        assert periods.label(D(2025, 2, 1), D(2025, 4, 30), get_windows()) == (2026, "Q1")

    @pytest.mark.parametrize(
        ("end", "days", "expected"),
        [(D(2024, 11, 24), 84, "Q1"), (D(2025, 2, 16), 168, "H1"), (D(2025, 5, 11), 252, "M9")],
    )
    def test_labels_ytd_period_when_quarters_are_12_12_12_16_weeks(
        self, end: dt.date, days: int, expected: str
    ):
        start = D(2024, 9, 2)
        windows = periods.find_windows(
            [make_row(start, D(2025, 8, 31), fy=2025, filed=D(2025, 10, 10))]
        )

        assert (end - start).days + 1 == days
        assert periods.label(start, end, windows) == (2025, expected)


class TestFindWindows:
    def test_returns_two_years_and_open_year_when_reading_test_rows(self):
        windows = get_windows()

        assert [(w.fiscal_year, w.start, w.end) for w in windows] == [
            (2024, D(2023, 2, 1), D(2024, 1, 31)),
            (2025, D(2024, 2, 1), D(2025, 1, 31)),
            (2026, D(2025, 2, 1), None),
        ]
        assert windows[1].quarter_ends == {1: D(2024, 4, 30), 2: D(2024, 7, 31), 3: D(2024, 10, 31)}

    def test_uses_offset_of_other_years_when_first_filing_is_a_later_comparative(self):
        rows = [
            make_row(D(2022, 2, 1), D(2023, 1, 31), fy=2024, filed=D(2024, 3, 10)),
            make_row(D(2023, 2, 1), D(2024, 1, 31), fy=2024, filed=D(2024, 3, 10)),
        ]

        windows = periods.find_windows(rows)

        assert [w.fiscal_year for w in windows] == [2023, 2024, 2025]

    def test_returns_empty_list_when_no_annual_row_exists(self):
        rows = [
            make_row(
                D(2024, 2, 1),
                D(2024, 4, 30),
                fy=2025,
                filed=D(2024, 5, 20),
                form="10-Q",
                fp="Q1",
            )
        ]

        assert periods.find_windows(rows) == []

    def test_ignores_year_row_when_its_period_ends_after_its_filing_date(self):
        rows = [
            make_row(D(2024, 1, 1), D(2024, 12, 31), fy=2024, filed=D(2025, 2, 25)),
            make_row(D(2025, 1, 1), D(2025, 12, 31), fy=2024, filed=D(2025, 2, 25)),
        ]

        windows = periods.find_windows(rows)

        assert [(w.fiscal_year, w.end) for w in windows] == [(2024, D(2024, 12, 31)), (2025, None)]

    def test_counts_from_nearest_trusted_year_when_52_week_years_end_near_january_1(self):
        rows = [
            make_row(D(2009, 1, 4), D(2010, 1, 2), fy=2010, filed=D(2011, 2, 25)),
            make_row(D(2010, 1, 3), D(2011, 1, 1), fy=2010, filed=D(2011, 2, 25)),
            make_row(D(2011, 1, 2), D(2011, 12, 31), fy=2011, filed=D(2012, 2, 25)),
            make_row(D(2012, 1, 1), D(2012, 12, 29), fy=2012, filed=D(2013, 2, 25)),
            make_row(D(2012, 12, 30), D(2013, 12, 28), fy=2013, filed=D(2014, 2, 25)),
        ]

        windows = periods.find_windows(rows)

        assert [w.fiscal_year for w in windows] == [2009, 2010, 2011, 2012, 2013, 2014]

    def test_finds_no_quarter_end_when_row_spans_51_days_from_year_start(self):
        rows = [
            make_row(D(2024, 1, 1), D(2024, 12, 31), fy=2024, filed=D(2025, 2, 25)),
            make_row(D(2025, 1, 1), D(2025, 2, 20), fy=2024, filed=D(2025, 2, 25)),
        ]

        assert periods.find_windows(rows)[-1].quarter_ends == {}


class TestRow:
    @pytest.mark.parametrize("field", ["tag", "unit", "value", "accession"])
    def test_raises_when_a_filed_field_is_absent(self, field: str):
        row = make_row(D(2024, 1, 1), D(2024, 12, 31), fy=2024, filed=D(2025, 2, 25))

        with pytest.raises(ValidationError, match=field):
            periods.Row.model_validate(row.model_dump(exclude={field}))


class TestDeriveQuarters:
    def test_derives_q4_fy2024_revenue_when_fy_and_m9_are_filed(self):
        q4 = find_quarter(get_quarters("revenue", ALL), "FY2024Q4")

        assert q4.value == 100
        assert q4.formula_id == "q4_derive"
        assert q4.known_at == D(2024, 3, 10)
        assert (q4.period_start, q4.period_end) == (D(2023, 11, 1), D(2024, 1, 31))

    def test_derives_q4_fy2025_revenue_from_two_facts_when_m9_is_filed(self):
        q4 = find_quarter(get_quarters("revenue", ALL), "FY2025Q4")

        assert q4.value == 150
        assert q4.formula_id == "q4_derive"
        assert q4.known_at == D(2025, 3, 10)
        assert len(q4.ids) == 2

    def test_derives_q4_from_three_quarters_when_m9_row_is_removed(self):
        rows = drop_rows("revenue", ("2024-02-01", "2024-10-31"))

        q4 = find_quarter(get_quarters("revenue", ALL, rows), "FY2025Q4")

        assert q4.value == 150
        assert len(q4.ids) == 4

    def test_returns_eight_revenue_quarters_when_two_years_are_filed(self):
        quarters = get_quarters("revenue", ALL)

        assert [q.value for q in quarters] == [70, 80, 90, 100, 100, 120, 130, 150]
        assert [q.fiscal_label for q in quarters][:2] == ["FY2024Q1", "FY2024Q2"]

    def test_differences_year_to_date_cfo_when_no_discrete_quarter_is_filed(self):
        quarters = get_quarters("cfo", ALL)

        assert [q.value for q in quarters] == [30, 40, 50, 60]
        assert [q.formula_id for q in quarters] == ["reported", "ytd_diff", "ytd_diff", "q4_derive"]
        assert [q.period for q in quarters] == ["Q"] * 4

    def test_takes_h1_filing_date_when_cfo_q2_is_derived(self):
        q2 = find_quarter(get_quarters("cfo", ALL), "FY2025Q2")

        assert q2.known_at == D(2024, 8, 20)
        assert (q2.period_start, q2.period_end) == (D(2024, 5, 1), D(2024, 7, 31))
        assert len(q2.ids) == 2

    def test_subtracts_three_quarters_when_net_income_has_no_m9(self):
        q4 = find_quarter(get_quarters("net_income", ALL), "FY2025Q4")

        assert q4.value == 28
        assert q4.formula_id == "q4_derive"

    def test_marks_q4_eps_as_approximate_when_derived(self):
        q4 = find_quarter(get_quarters("eps_diluted", ALL), "FY2025Q4")

        assert q4.value == pytest.approx(2.66)
        assert q4.formula_id == "q4_derive"
        assert "derived_eps_approx" in q4.warnings

    def test_fills_q4_shares_with_fy_average_when_kind_is_average(self):
        q4 = find_quarter(get_quarters("shares_diluted", ALL), "FY2025Q4")

        assert q4.value == 10.3
        assert q4.formula_id == "q4_fy_average"
        assert "q4_is_fy_average" in q4.warnings

    def test_keeps_restated_q2_without_warning_when_quarters_sum_within_tolerance(self):
        rows = restate(build_test_rows(), 118.0)

        quarters = [
            q for q in get_quarters("revenue", D(2025, 8, 20), rows) if q.fiscal_year == 2025
        ]

        assert [q.value for q in quarters] == [100, 118, 130, 150]
        assert all(q.warnings == [] for q in quarters)

    def test_warns_on_four_quarters_when_restated_quarters_miss_fy_by_two_percent(self):
        rows = restate(build_test_rows(), 110.0)

        quarters = [
            q for q in get_quarters("revenue", D(2025, 8, 20), rows) if q.fiscal_year == 2025
        ]

        assert [q.value for q in quarters] == [100, 110, 130, 150]
        assert all("quarters_do_not_sum" in q.warnings for q in quarters)

    def test_keeps_instant_value_when_stock_metric_has_quarter_end_point(self):
        point = make_point(D(2024, 7, 31), 55.0, 2025, "Q2", D(2024, 8, 20))

        [quarter] = periods.derive_quarters([point], "stock")

        assert quarter.value == 55.0
        assert quarter.formula_id == "reported"
        assert quarter.period == "point"
        assert quarter.fiscal_label == "FY2025Q2"

    def test_fills_q4_slot_with_fy_instant_when_stock_series(self):
        point = make_point(D(2025, 1, 31), 60.0, 2025, "FY", D(2025, 3, 10))

        [quarter] = periods.derive_quarters([point], "stock")

        assert quarter.fiscal_period == "Q4"
        assert quarter.fiscal_label == "FY2025Q4"
        assert quarter.period_end == D(2025, 1, 31)

    def test_leaves_quarter_out_when_neither_discrete_nor_ytd_row_is_visible(self):
        rows = drop_rows("revenue", ("2024-05-01", "2024-07-31"), ("2024-02-01", "2024-07-31"))

        labels = [q.fiscal_label for q in get_quarters("revenue", ALL, rows)]

        assert "FY2025Q2" not in labels
        assert labels[-3:] == ["FY2025Q1", "FY2025Q3", "FY2025Q4"]

    def test_leaves_quarter_out_when_year_to_date_value_is_none(self):
        first, half = get_values("cfo", D(2024, 9, 1))
        half = half.model_copy(update={"value": None, "ids": [], "known_at": None})

        quarters = periods.derive_quarters([first, half], "flow")

        assert [q.fiscal_label for q in quarters] == ["FY2025Q1"]

    def test_warns_mixed_vintages_when_m9_is_restated_after_the_10k(self):
        recast = RESTATED._replace(start="2024-02-01", end="2024-10-31", value=340.0)
        rows = [*build_test_rows(), *build_rows([recast])]

        before = find_quarter(get_quarters("revenue", ALL, rows), "FY2025Q4")
        after = find_quarter(get_quarters("revenue", D(2025, 8, 20), rows), "FY2025Q4")

        assert (before.value, before.warnings) == (150, [])
        assert after.value == 160
        assert "mixed_vintages" in after.warnings

    @pytest.mark.parametrize("newest_first", [False, True])
    def test_keeps_newest_value_when_one_fiscal_period_has_two_values(self, newest_first: bool):
        old = make_point(D(2024, 7, 31), 55.0, 2025, "Q2", D(2024, 8, 20))
        new = make_point(D(2024, 7, 31), 54.0, 2025, "Q2", D(2025, 8, 20))

        [quarter] = periods.derive_quarters([new, old] if newest_first else [old, new], "stock")

        assert (quarter.value, quarter.known_at) == (54.0, D(2025, 8, 20))


class TestSumTtm:
    def test_sums_four_quarters_when_10k_is_not_yet_filed(self):
        ttm = get_ttm("revenue", D(2024, 12, 1))

        assert ttm.value == 450
        assert ttm.known_at == D(2024, 11, 20)
        assert (ttm.period_start, ttm.period_end) == (D(2023, 11, 1), D(2024, 10, 31))
        assert ttm.period == "TTM"
        assert ttm.fiscal_period == "Q3"
        assert ttm.formula_id == "ttm"
        assert len(ttm.ids) == 5

    def test_ignores_10k_when_it_is_filed_after_the_visible_date(self):
        assert get_ttm("revenue", D(2025, 3, 9)).value == 450

    def test_equals_fy_revenue_when_10k_is_visible(self):
        ttm = get_ttm("revenue", ALL)

        assert ttm.value == 500
        assert ttm.fiscal_label == "FY2025Q4"

    def test_sums_derived_cfo_quarters_when_10k_is_visible(self):
        assert get_ttm("cfo", ALL).value == 180

    def test_takes_latest_shares_when_kind_is_average(self):
        ttm = get_ttm("shares_diluted", ALL)

        assert ttm.value == 10.3
        assert ttm.formula_id == "latest"
        assert ttm.period == "point"

    def test_takes_q3_shares_when_10k_is_not_yet_filed(self):
        ttm = get_ttm("shares_diluted", D(2024, 12, 1))

        assert ttm.value == 10.4
        assert ttm.formula_id == "latest"

    def test_sums_eps_to_fy_eps_when_q4_is_derived(self):
        ttm = get_ttm("eps_diluted", ALL)

        assert ttm.value == pytest.approx(9.71)
        assert "derived_eps_approx" in ttm.warnings

    def test_returns_none_with_missing_quarter_when_q2_and_h1_rows_are_removed(self):
        rows = drop_rows("revenue", ("2024-05-01", "2024-07-31"), ("2024-02-01", "2024-07-31"))

        ttm = get_ttm("revenue", ALL, rows)

        assert ttm.value is None
        assert "missing_quarter:FY2025Q2" in ttm.warnings
        assert ttm.ids == []
        assert ttm.known_at is None

    def test_returns_none_with_missing_quarter_when_grid_holds_a_none_quarter(self):
        quarters = get_quarters("revenue", ALL)
        quarters[-2] = quarters[-2].model_copy(update={"value": None})

        ttm = periods.sum_ttm(quarters, "flow")

        assert ttm.value is None
        assert ttm.warnings == ["missing_quarter:FY2025Q3"]

    def test_names_earlier_quarters_when_fewer_than_four_exist(self):
        ttm = periods.sum_ttm(get_quarters("cfo", D(2024, 12, 1)), "flow")

        assert ttm.value is None
        assert ttm.warnings == ["missing_quarter:FY2024Q4"]

    def test_raises_value_error_and_not_not_loaded_when_no_quarter_exists(self):
        with pytest.raises(ValueError, match="no quarter") as error:
            periods.sum_ttm([], "flow")

        assert not isinstance(error.value, NotLoaded)

    def test_returns_none_with_missing_quarter_when_latest_stock_value_is_none(self):
        point = make_point(D(2024, 7, 31), 55.0, 2025, "Q2", D(2024, 8, 20))
        empty = point.model_copy(update={"value": None, "ids": [], "known_at": None})

        ttm = periods.sum_ttm(periods.derive_quarters([empty], "stock"), "stock")

        assert ttm.value is None
        assert ttm.warnings == ["missing_quarter:FY2025Q2"]


class TestCheckSplits:
    def test_warns_without_rescaling_when_split_lies_between_eps_inputs(self):
        quarters = get_quarters("eps_diluted", ALL)
        ttm = periods.sum_ttm(quarters, "per_share")
        known = [q.known_at for q in quarters if q.known_at is not None]

        checked = periods.check_splits(ttm, known, [D(2024, 9, 15)], "per_share")

        assert (min(known), max(known)) == (D(2024, 5, 20), D(2025, 3, 10))
        assert checked.value == ttm.value
        assert "split_in_window" in checked.warnings

    def test_warns_when_split_date_equals_the_newest_input(self):
        ttm = get_ttm("eps_diluted", ALL)

        checked = periods.check_splits(
            ttm, [D(2024, 5, 20), D(2025, 3, 10)], [D(2025, 3, 10)], "per_share"
        )

        assert "split_in_window" in checked.warnings

    def test_adds_no_warning_when_split_is_after_the_newest_input(self):
        ttm = get_ttm("eps_diluted", ALL)

        checked = periods.check_splits(
            ttm, [D(2024, 5, 20), D(2025, 3, 10)], [D(2025, 6, 1)], "per_share"
        )

        assert "split_in_window" not in checked.warnings

    def test_adds_no_warning_when_kind_is_flow(self):
        ttm = get_ttm("revenue", ALL)

        checked = periods.check_splits(
            ttm, [D(2024, 5, 20), D(2025, 3, 10)], [D(2024, 9, 15)], "flow"
        )

        assert "split_in_window" not in checked.warnings
