import datetime as dt
import json
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import pytest
from rows import CIK, RESTATED, TAGS, TEST_LINES, Line, build_rows, make_document
from web import Web, get_facts_url

from thesischeck import facts, store, tagmap
from thesischeck.config import Config
from thesischeck.facts import Fact, Value
from thesischeck.fetch import Client

D = dt.date
MAP = tagmap.load_map()
EXTRA_LINES = [
    Line("revenue", "fy_2025", "2023-02-01", "2024-01-31", 340.0),
    Line("revenue", "8k_2025", "2024-08-01", "2024-10-31", 999.0),
    Line("cash", "q1_2025", None, "2024-01-31", 45.0),
    Line("cash", "q1_2025", None, "2024-04-30", 50.0),
    Line("cash", "q2_2025", None, "2024-07-31", 55.0),
    Line("cash", "q3_2025", None, "2024-10-31", 60.0),
    Line("cash", "fy_2025", None, "2025-01-31", 65.0),
    Line("cash", "fy_2025", None, "2024-01-31", 45.0),
    Line("shares_outstanding", "q1_2025", None, "2024-05-15", 10.1),
    Line("shares_outstanding", "fy_2025", None, "2025-03-01", 10.3),
    Line("other_income", "q1_2025", "2024-02-01", "2024-04-30", 5.0),
]


def build_document(*, restated: float | None = RESTATED.value) -> dict[str, Any]:
    """Return the TEST document. `restated` is the Q2 FY2025 revenue filed in 2025, or None."""
    lines = [*TEST_LINES, *EXTRA_LINES]
    if restated is not None:
        lines.append(RESTATED._replace(value=restated))
    return make_document(lines)


def set_document(web: Web, document: dict[str, Any]) -> None:
    web.pages[get_facts_url(CIK)] = json.dumps(document).encode()


def add_revenue_tag(document: dict[str, Any], concept: str, value: float) -> None:
    """Report Q2 FY2025 revenue under the us-gaap `concept`, in the Q2 FY2026 10-Q."""
    [row] = build_rows([RESTATED._replace(value=value)])
    item = {key: val for key, val in row.items() if key not in ("metric", "unit")}
    document["facts"]["us-gaap"][concept] = {"units": {"USD": [item]}}


@pytest.fixture
def sec(source: Web, cfg: Config, con: duckdb.DuckDBPyConnection) -> Client:
    set_document(source, build_document())
    return source.connect(cfg, con)


@pytest.fixture
def loaded(con: duckdb.DuckDBPyConnection, sec: Client) -> duckdb.DuckDBPyConnection:
    facts.load(con, sec, ["TEST"])
    return con


def get_numbers(values: list[Value]) -> list[float | None]:
    return [None if v.value is None else round(v.value, 6) for v in values]


def find_q2_revenue(found: list[Fact]) -> list[Fact]:
    return [f for f in found if f.metric == "revenue" and f.fiscal_label == "FY2025Q2"]


def list_statement(statement: str) -> list[str]:
    return [name for name, entry in MAP.items() if entry.statement == statement]


class TestLoad:
    def test_adds_zero_rows_when_loading_twice(self, con, sec):
        first = facts.load(con, sec, ["TEST"])
        second = facts.load(con, sec, ["TEST"])

        assert first[0].rows_added > 0
        assert second[0].rows_added == 0
        assert second[0].rows_total == first[0].rows_total

    def test_keeps_one_fact_with_first_filing_date_when_comparative_is_equal(
        self, con, source, sec
    ):
        set_document(source, build_document(restated=120.0))

        facts.load(con, sec, ["TEST"])
        found = find_q2_revenue(facts.get_facts(con, "TEST", ["revenue"], vintages=True))

        assert [(f.value, f.known_at) for f in found] == [(120.0, D(2024, 8, 20))]

    def test_stores_two_facts_when_comparative_differs(self, loaded):
        found = find_q2_revenue(facts.get_facts(loaded, "TEST", ["revenue"], vintages=True))

        assert [f.value for f in found] == [120.0, 118.0]
        assert len({f.fact_id for f in found}) == 2

    def test_keeps_one_fact_when_10k_repeats_a_value(self, loaded):
        found = facts.get_facts(loaded, "TEST", ["revenue"], vintages=True)

        assert [f.known_at for f in found if f.fiscal_label == "FY2024"] == [D(2024, 3, 10)]

    def test_keeps_fact_ids_when_store_is_dropped_and_reloaded(self, loaded, sec, tmp_path: Path):
        before = {f.fact_id for f in facts.get_facts(loaded, "TEST", vintages=True)}
        other = store.connect(tmp_path / "second.duckdb")

        facts.load(other, sec, ["TEST"])
        after = {f.fact_id for f in facts.get_facts(other, "TEST", vintages=True)}
        other.close()

        assert after == before
        assert all(len(i) == 16 and int(i, 16) >= 0 for i in after)

    def test_drops_and_counts_row_when_form_is_8k(self, con, sec):
        [result] = facts.load(con, sec, ["TEST"])
        values = [f.value for f in facts.get_facts(con, "TEST", vintages=True)]

        assert result.dropped["form"] == 1
        assert 999.0 not in values

    def test_counts_row_when_tag_is_not_in_the_map(self, con, sec):
        [result] = facts.load(con, sec, ["TEST"])

        assert result.dropped["tag"] == 1

    def test_drops_row_as_no_period_when_dates_fit_no_period(self, con, source, sec):
        odd = Line("cfo", "q3_2025", "2024-03-15", "2024-09-20", 1.0)
        set_document(source, make_document([*TEST_LINES, odd]))

        [result] = facts.load(con, sec, ["TEST"])

        assert result.dropped == {"no_period": 1}

    def test_labels_periods_from_dates_when_rows_are_loaded(self, loaded):
        found = facts.get_facts(loaded, "TEST", vintages=True)
        labels = {(f.metric, f.period_start, f.period_end): f.fiscal_label for f in found}

        assert labels[("revenue", D(2024, 2, 1), D(2024, 4, 30))] == "FY2025Q1"
        assert labels[("revenue", D(2024, 2, 1), D(2024, 7, 31))] == "FY2025H1"
        assert labels[("revenue", D(2024, 2, 1), D(2024, 10, 31))] == "FY2025M9"
        assert labels[("net_income", D(2024, 5, 1), D(2024, 7, 31))] == "FY2025Q2"
        assert labels[("cash", None, D(2024, 1, 31))] == "FY2024"
        assert labels[("cash", None, D(2024, 7, 31))] == "FY2025Q2"

    def test_takes_fiscal_year_of_filing_when_metric_is_a_cover_value(self, loaded):
        found = facts.get_facts(loaded, "TEST", ["shares_outstanding"])

        assert [(f.fiscal_year, f.fiscal_period) for f in found] == [(2025, None), (2025, None)]

    def test_reports_latest_known_at_when_loaded(self, con, sec):
        [result] = facts.load(con, sec, ["TEST"])

        assert result.latest_known_at == D(2025, 8, 20)
        assert result.source == "facts"
        assert result.key == "TEST"

    def test_writes_sic_year_end_and_former_names_when_loaded(self, loaded):
        rows = loaded.execute(
            "SELECT ticker, sic, fiscal_year_end, aliases FROM companies WHERE cik = ? "
            "ORDER BY ticker",
            [CIK],
        ).fetchall()

        assert [row[:3] for row in rows] == [("TEST", "3674", "0131"), ("TESTB", "3674", "0131")]
        assert all("Test Old Corp" in row[3] for row in rows)

    def test_skips_without_transport_when_loaded_an_hour_ago(self, loaded, source, sec):
        loaded.execute("UPDATE loads SET loaded_at = loaded_at - INTERVAL 1 HOUR")
        source.requests.clear()

        [result] = facts.load(loaded, sec, ["TEST"], max_age=dt.timedelta(days=1))

        assert result.skipped is True
        assert result.rows_added == 0
        assert result.rows_total > 0
        assert source.requests == []

    def test_loads_again_when_load_is_older_than_max_age(self, loaded, source, sec):
        loaded.execute("UPDATE loads SET loaded_at = loaded_at - INTERVAL 2 DAY")
        source.requests.clear()
        source.pass_days(2)

        [result] = facts.load(loaded, sec, ["TEST"], max_age=dt.timedelta(days=1))

        assert result.skipped is False
        assert get_facts_url(CIK) in source.list_urls()

    def test_reads_archive_without_api_call_when_bulk_is_set(self, con, source, sec, tmp_path):
        bulk = tmp_path / "companyfacts.zip"
        with zipfile.ZipFile(bulk, "w") as archive:
            archive.writestr(f"CIK{CIK}.json", json.dumps(build_document()))
        del source.pages[get_facts_url(CIK)]

        [result] = facts.load(con, sec, ["TEST"], bulk=bulk)

        assert result.rows_added > 0
        assert get_facts_url(CIK) not in source.list_urls()

    def test_adds_zero_rows_with_warning_when_document_has_only_ifrs(self, con, source, sec):
        set_document(source, make_document(TEST_LINES, taxonomy="ifrs-full"))

        [result] = facts.load(con, sec, ["TEST"])

        assert result.rows_added == 0
        assert result.warnings == ["unsupported:no_us_gaap"]

    def test_returns_error_and_loads_next_ticker_when_first_document_is_not_found(self, con, sec):
        missing, found = facts.load(con, sec, ["OTHER", "TEST"])

        assert (missing.key, missing.rows_added, missing.warnings) == (
            "OTHER",
            0,
            ["error:not_found"],
        )
        assert (found.key, found.warnings) == ("TEST", [])
        assert found.rows_added > 0

    def test_returns_error_and_loads_next_ticker_when_first_ticker_is_unknown(self, con, sec):
        unknown, found = facts.load(con, sec, ["ZZZZ", "TEST"])

        assert (unknown.key, unknown.rows_total, unknown.warnings) == (
            "ZZZZ",
            0,
            ["error:unknown_ticker"],
        )
        assert found.rows_added > 0

    def test_returns_bad_body_when_document_is_not_json(self, con, source, sec):
        source.pages[get_facts_url(CIK)] = b"<html>busy</html>"

        [result] = facts.load(con, sec, ["TEST"])

        assert result.warnings == ["error:bad_body"]

    def test_writes_nothing_when_load_fails_inside_the_write(self, con, sec, monkeypatch):
        def break_load(*args: object) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(facts, "write_load", break_load)
        with pytest.raises(KeyboardInterrupt):
            facts.load(con, sec, ["TEST"])

        assert con.execute("SELECT count(*) FROM facts").fetchone() == (0,)
        assert con.execute("SELECT sic FROM companies WHERE ticker = 'TEST'").fetchone() == (None,)

    def test_counts_row_as_malformed_when_row_has_no_filed_date(self, con, source, sec):
        document = build_document()
        units = document["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"]
        del units[0]["filed"]
        set_document(source, document)

        [result] = facts.load(con, sec, ["TEST"])

        assert result.dropped["malformed"] == 1

    def test_strips_and_upper_cases_ticker_at_every_entry_when_ticker_has_spaces(self, con, sec):
        [result] = facts.load(con, sec, [" test "])

        assert result.key == "TEST"
        assert facts.get_facts(con, " test ")
        assert facts.ttm(con, " test ", "revenue").ticker == "TEST"
        assert facts.get_series(con, " test ", "revenue")
        assert facts.get_statements(con, " test ").ticker == "TEST"
        assert {c.ticker for c in facts.get_coverage(con, [" test "])} == {"TEST"}

    def test_opens_bulk_archive_once_when_loading_two_tickers(
        self, con, source, sec, tmp_path, monkeypatch
    ):
        bulk = tmp_path / "companyfacts.zip"
        with zipfile.ZipFile(bulk, "w") as archive:
            archive.writestr(f"CIK{CIK}.json", json.dumps(build_document()))
        opened: list[object] = []
        real = zipfile.ZipFile

        def open_archive(*args: Any, **kwargs: Any) -> zipfile.ZipFile:
            opened.append(args[0])
            return real(*args, **kwargs)

        monkeypatch.setattr(zipfile, "ZipFile", open_archive)

        results = facts.load(con, sec, ["TEST", "TESTB"], bulk=bulk)

        assert [r.warnings for r in results] == [[], []]
        assert opened == [bulk]


class TestFacts:
    def test_hides_later_rows_when_as_of_is_before_the_10k(self, loaded):
        found = facts.get_facts(loaded, "TEST", as_of=D(2025, 3, 9), vintages=True)

        assert found
        assert max(f.known_at for f in found) <= D(2025, 3, 9)
        assert "FY2025" not in {f.fiscal_label for f in found}

    @pytest.mark.parametrize(
        ("day", "vintages", "expected"),
        [
            (D(2025, 8, 19), False, [(120.0, D(2024, 8, 20))]),
            (D(2025, 8, 20), False, [(118.0, D(2025, 8, 20))]),
            (D(2025, 8, 20), True, [(120.0, D(2024, 8, 20)), (118.0, D(2025, 8, 20))]),
            (D(2025, 8, 19), True, [(120.0, D(2024, 8, 20))]),
        ],
    )
    def test_returns_visible_vintages_when_q2_revenue_was_restated(
        self, loaded, day: D, vintages: bool, expected: list[tuple[float, D]]
    ):
        found = facts.get_facts(loaded, "TEST", ["revenue"], as_of=day, vintages=vintages)

        assert [(f.value, f.known_at) for f in find_q2_revenue(found)] == expected

    def test_keeps_one_visible_row_per_period_when_as_of_is_each_known_at(self, loaded):
        everything = facts.get_facts(loaded, "TEST", vintages=True)

        for day in sorted({f.known_at for f in everything}):
            found = facts.as_of(everything, day)
            keys = [(f.metric, f.period_start, f.period_end) for f in found]

            assert max(f.known_at for f in found) <= day
            assert len(keys) == len(set(keys))

    def test_filters_on_period_end_when_start_and_end_are_set(self, loaded):
        found = facts.get_facts(
            loaded, "TEST", ["revenue"], start=D(2024, 4, 30), end=D(2024, 7, 31)
        )

        assert {f.period_end for f in found} == {D(2024, 4, 30), D(2024, 7, 31)}

    def test_raises_not_loaded_when_ticker_was_never_loaded(self, loaded):
        with pytest.raises(facts.NotLoaded):
            facts.get_facts(loaded, "OTHER")

    def test_raises_unknown_ticker_when_ticker_is_not_known(self, loaded):
        with pytest.raises(facts.UnknownTicker):
            facts.get_facts(loaded, "ZZZZ")

    def test_returns_same_facts_with_own_ticker_when_two_tickers_share_a_cik(self, loaded):
        first = facts.get_facts(loaded, "TEST", vintages=True)
        second = facts.get_facts(loaded, "TESTB", vintages=True)

        assert [f.fact_id for f in first] == [f.fact_id for f in second]
        assert {f.ticker for f in first} == {"TEST"}
        assert {f.ticker for f in second} == {"TESTB"}

    def test_returns_fact_when_id_comes_from_a_value(self, loaded):
        values = [
            *facts.get_quarters(loaded, "TEST", as_of=D(2025, 3, 10))["revenue"],
            facts.ttm(loaded, "TEST", "revenue", as_of=D(2025, 3, 10)),
        ]
        ids = {i for v in values for i in v.ids}

        assert len(ids) > 4
        for fact_id in ids:
            fact = facts.get_fact(loaded, fact_id)
            assert fact is not None
            assert fact.fact_id == fact_id
            assert fact.ticker == "TEST"

    def test_returns_none_when_fact_id_is_unknown(self, loaded):
        assert facts.get_fact(loaded, "0000000000000000") is None

    def test_keeps_best_ranked_tag_per_period_when_a_newer_fallback_tag_reports_it(
        self, con, source, sec
    ):
        document = build_document(restated=None)
        add_revenue_tag(document, "Revenues", 121.0)
        set_document(source, document)
        facts.load(con, sec, ["TEST"])

        newest = find_q2_revenue(facts.get_facts(con, "TEST", ["revenue"]))
        every = facts.get_facts(con, "TEST", ["revenue"], vintages=True)
        visible = find_q2_revenue(facts.as_of(every, D(2025, 9, 1)))
        [quarter] = [
            v
            for v in facts.get_quarters(con, "TEST", ["revenue"])["revenue"]
            if v.fiscal_label == "FY2025Q2"
        ]

        assert [(f.value, f.tag) for f in newest] == [(120.0, TAGS["revenue"])]
        assert [(f.value, f.tag) for f in visible] == [(120.0, TAGS["revenue"])]
        assert len(find_q2_revenue(every)) == 2
        assert (quarter.value, quarter.warnings) == (120.0, ["tag_conflict"])


class TestSeries:
    def test_returns_last_four_quarters_oldest_first_when_freq_is_quarter(self, loaded):
        found = facts.get_series(
            loaded, "TEST", "revenue", freq="quarter", as_of=D(2025, 3, 10), n=4
        )

        assert get_numbers(found) == [100, 120, 130, 150]

    def test_returns_fiscal_years_when_freq_is_annual(self, loaded):
        found = facts.get_series(loaded, "TEST", "revenue", freq="annual", as_of=D(2025, 3, 10))

        assert get_numbers(found) == [340, 500]
        assert [v.fiscal_label for v in found] == ["FY2024", "FY2025"]

    def test_returns_rolling_ttm_when_freq_is_ttm(self, loaded):
        found = facts.get_series(loaded, "TEST", "revenue", freq="ttm", as_of=D(2025, 3, 10), n=2)

        assert get_numbers(found) == [450, 500]

    def test_raises_unknown_metric_when_metric_is_not_in_the_map(self, loaded):
        with pytest.raises(facts.UnknownMetric):
            facts.get_series(loaded, "TEST", "ebitda")


class TestQuarters:
    def test_fills_an_aligned_grid_when_as_of_follows_the_10k(self, loaded):
        found = facts.get_quarters(loaded, "TEST", as_of=D(2025, 3, 10))
        labels = [v.fiscal_label for v in found["revenue"]]

        assert set(found) == set(MAP)
        assert len(MAP) == 39
        assert labels == [f"FY{y}Q{q}" for y in (2024, 2025) for q in (1, 2, 3, 4)]
        assert get_numbers(found["revenue"]) == [70, 80, 90, 100, 100, 120, 130, 150]
        assert get_numbers(found["cfo"]) == [None, None, None, None, 30, 40, 50, 60]
        for values in found.values():
            assert [v.period_end for v in values] == [v.period_end for v in found["revenue"]]

    def test_returns_one_key_with_last_quarters_when_metric_and_n_are_set(self, loaded):
        found = facts.get_quarters(loaded, "TEST", ["revenue"], as_of=D(2025, 3, 10), n=4)

        assert list(found) == ["revenue"]
        assert get_numbers(found["revenue"]) == [100, 120, 130, 150]

    def test_ends_at_the_open_quarter_when_as_of_is_before_the_10k(self, loaded):
        found = facts.get_quarters(loaded, "TEST", as_of=D(2024, 12, 1))

        assert all(len(values) == 7 for values in found.values())
        assert found["revenue"][-1].fiscal_label == "FY2025Q3"

    def test_places_point_values_in_quarter_slots_when_kind_is_stock_or_cover(self, loaded):
        found = facts.get_quarters(loaded, "TEST", ["cash", "shares_outstanding"])

        assert get_numbers(found["cash"]) == [None, None, None, 45, 50, 55, 60, 65]
        assert get_numbers(found["shares_outstanding"])[4:] == [10.1, None, None, 10.3]

    def test_marks_split_when_split_date_lies_between_inputs(self, loaded):
        loaded.execute("INSERT INTO splits VALUES ('TEST', ?, 10.0)", [D(2024, 9, 15)])

        found = facts.get_quarters(loaded, "TEST", ["eps_diluted", "revenue"], as_of=D(2025, 3, 10))
        ttm = facts.ttm(loaded, "TEST", "eps_diluted", as_of=D(2025, 3, 10))

        assert "split_in_window" in found["eps_diluted"][-1].warnings
        assert "split_in_window" not in found["eps_diluted"][-4].warnings
        assert all("split_in_window" not in v.warnings for v in found["revenue"])
        assert "split_in_window" in ttm.warnings


class TestTtm:
    def test_sums_four_quarters_when_as_of_is_before_the_10k(self, loaded):
        found = facts.ttm(loaded, "TEST", "revenue", as_of=D(2024, 12, 1))

        assert found.value == 450
        assert found.known_at == D(2024, 11, 20)

    def test_returns_none_with_missing_input_when_cost_of_revenue_is_absent(self, loaded):
        found = facts.ttm(loaded, "TEST", "gross_profit")

        assert found.value is None
        assert "missing_input:gross_profit" in found.warnings

    def test_returns_none_with_missing_quarter_when_grid_is_short(self, loaded):
        found = facts.ttm(loaded, "TEST", "revenue", as_of=D(2023, 9, 1))

        assert found.value is None
        assert "missing_quarter:FY2023Q4" in found.warnings

    def test_says_nothing_is_known_when_as_of_is_before_the_first_filing(self, loaded):
        with pytest.raises(facts.NotLoaded, match="nothing known on or before 2020-01-01"):
            facts.ttm(loaded, "TEST", "revenue", as_of=D(2020, 1, 1))


@pytest.mark.parametrize(
    "read",
    [
        lambda con: facts.get_quarters(con, "TEST"),
        lambda con: facts.get_statements(con, "TEST", freq="ttm"),
        lambda con: facts.get_series(con, "TEST", "gross_profit", freq="annual"),
        lambda con: facts.ttm(con, "TEST", "cfo"),
        lambda con: facts.get_coverage(con),
        lambda con: facts.get_facts(con, "TEST", ["revenue"]),
    ],
)
def test_parses_tag_map_once_when_a_read_runs(loaded, monkeypatch, read):
    parsed: list[object] = []
    real = tagmap._parse

    def parse(raw: dict[str, Any]) -> dict[str, tagmap.MetricEntry]:
        parsed.append(raw)
        return real(raw)

    monkeypatch.setattr(tagmap, "_parse", parse)

    read(loaded)

    assert len(parsed) == 1


GRID = (
    facts.Quarter(2025, 1, D(2024, 2, 1), D(2024, 4, 30)),
    facts.Quarter(2025, 2, D(2024, 5, 1), D(2024, 7, 31)),
)


class TestMakeQuarters:
    @staticmethod
    def make_value(value: float, year: int, period: str, known_at: D) -> Value:
        return Value.model_validate(
            {
                "ticker": "TEST",
                "metric": "revenue",
                "value": value,
                "unit": "USD",
                "period": "Q",
                "period_start": D(2024, 5, 1),
                "period_end": D(2024, 7, 31),
                "fiscal_year": year,
                "fiscal_period": period,
                "fiscal_label": f"FY{year}{period}",
                "known_at": known_at,
                "formula_id": "reported",
            }
        )

    @pytest.mark.parametrize("newest_first", [False, True])
    def test_keeps_newest_value_when_two_values_meet_in_one_slot(self, newest_first: bool):
        view = facts.View(
            ticker="TEST",
            facts=[],
            quarters=list(GRID),
            years=[],
            by_id={},
            accession_ends={},
            splits=[],
            entries=MAP,
        )
        filed = self.make_value(120.0, 2025, "Q2", D(2024, 8, 20))
        relabeled = self.make_value(118.0, 2026, "Q1", D(2025, 8, 20))
        resolved = [relabeled, filed] if newest_first else [filed, relabeled]

        quarters = facts.make_quarters(view, MAP["revenue"], resolved)

        assert [(q.fiscal_label, q.value) for q in quarters] == [
            ("FY2025Q1", None),
            ("FY2025Q2", 118.0),
        ]


class TestStatements:
    def test_returns_aligned_lines_newest_first_when_freq_is_quarter(self, loaded):
        found = facts.get_statements(loaded, "TEST", freq="quarter", n=4, as_of=D(2025, 3, 10))
        lines = [*found.income, *found.cash_flow, *found.balance, *found.other]
        revenue = next(line for line in found.income if line.metric == "revenue")

        assert [p.label for p in found.periods] == [
            "FY2025Q4",
            "FY2025Q3",
            "FY2025Q2",
            "FY2025Q1",
        ]
        assert all(len(line.cells) == 4 for line in lines)
        assert get_numbers(revenue.cells) == [150, 130, 120, 100]
        assert [line.metric for line in found.income][:3] == [
            "revenue",
            "cost_of_revenue",
            "gross_profit",
        ]
        assert [line.metric for line in found.cash_flow] == list_statement("cash_flow")

    def test_labels_ttm_columns_when_freq_is_ttm(self, loaded):
        found = facts.get_statements(loaded, "TEST", freq="ttm", n=2, as_of=D(2025, 3, 10))
        revenue = next(line for line in found.income if line.metric == "revenue")

        assert [p.label for p in found.periods] == ["TTM FY2025Q4", "TTM FY2025Q3"]
        assert get_numbers(revenue.cells) == [500, 450]


class TestCoverage:
    def test_reports_ok_and_missing_when_fixture_is_loaded(self, loaded):
        found = {c.metric: c for c in facts.get_coverage(loaded, ["TEST"])}

        assert found["revenue"].status == "ok"
        assert found["revenue"].rank_used == 0
        assert found["revenue"].tag_used == (
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
        )
        assert found["revenue"].last_period_end == D(2025, 1, 31)
        assert found["gross_profit"].status == "missing"
        assert found["gross_profit"].periods_found == 0

    def test_reports_not_applicable_when_sic_is_excluded(self, loaded):
        loaded.execute("UPDATE companies SET sic = '6021' WHERE ticker = 'TEST'")

        found = {c.metric: c for c in facts.get_coverage(loaded, ["TEST"])}

        assert found["gross_profit"].status == "not_applicable"
        assert found["revenue"].status == "ok"

    def test_reports_fallback_with_rank_two_when_only_third_revenue_tag_is_filed(
        self, con, source, sec
    ):
        document = build_document(restated=None)
        document["facts"]["us-gaap"]["SalesRevenueNet"] = document["facts"]["us-gaap"].pop(
            TAGS["revenue"].split(":")[1]
        )
        set_document(source, document)
        facts.load(con, sec, ["TEST"])

        found = {c.metric: c for c in facts.get_coverage(con, ["TEST"])}

        assert found["revenue"].status == "fallback"
        assert found["revenue"].rank_used == 2
        assert found["revenue"].tag_used == "us-gaap:SalesRevenueNet"

    def test_covers_universe_and_unloaded_tickers_when_tickers_is_none(self, loaded):
        found = facts.get_coverage(loaded)

        assert {c.ticker for c in found} == {"OTHER", "TEST", "TESTB"}
        assert {c.status for c in found if c.ticker == "OTHER"} == {"missing"}


def test_lists_the_mapped_metrics_when_called():
    assert [d.name for d in facts.list_metrics()] == list(MAP)


def test_stores_filed_value_and_flips_it_on_read_when_tag_sign_is_negative(con, source, sec):
    line = Line("working_capital_change", "q1_2025", "2024-02-01", "2024-04-30", 25.0)
    set_document(source, make_document([*TEST_LINES, line]))

    facts.load(con, sec, ["TEST"])
    [fact] = facts.get_facts(con, "TEST", ["working_capital_change"])
    quarters = facts.get_quarters(con, "TEST", ["working_capital_change"])

    assert fact.tag == "us-gaap:IncreaseDecreaseInOperatingCapital"
    assert fact.value == 25.0
    stored = facts.get_fact(con, fact.fact_id)
    assert stored is not None
    assert stored.value == 25.0
    found = [v for v in quarters["working_capital_change"] if v.fiscal_label == "FY2025Q1"]
    assert [(v.value, v.ids) for v in found] == [(-25.0, [fact.fact_id])]
