import datetime as dt
import json
from typing import Any

import duckdb
import pytest
from fastapi.testclient import TestClient
from rows import CIK, FILINGS, RESTATED, TEST_LINES, Line, make_document
from web import Web, get_facts_url

from thesischeck import companies, facts, fetch, macro, prices
from thesischeck.config import Config
from thesischeck.serve import create_app

WORKING_CAPITAL = Line("working_capital_change", "q1_2025", "2024-02-01", "2024-04-30", 25.0)


@pytest.fixture
def api(config: Config) -> TestClient:
    return TestClient(create_app(config))


@pytest.fixture
def loader(api: TestClient, source: Web, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Return the API with `POST /load` on the real client over the fake web of `source`."""
    monkeypatch.setattr(fetch, "connect", source.connect)
    return api


@pytest.fixture
def chained(con: duckdb.DuckDBPyConnection, cfg: Config, source: Web) -> duckdb.DuckDBPyConnection:
    source.pages[get_facts_url(CIK)] = json.dumps(
        make_document([*TEST_LINES, WORKING_CAPITAL])
    ).encode()
    client = source.connect(cfg, con)
    companies.load_companies(con, client)
    facts.load(con, client, ["TEST"])
    prices.load(con, client, ["TEST"])
    macro.load(con, client, ["us10y"])
    return con


@pytest.fixture
def restated(con: duckdb.DuckDBPyConnection, cfg: Config, source: Web) -> duckdb.DuckDBPyConnection:
    """Return the store after a load of TEST with Q2 FY2025 revenue restated to 118 in 2025."""
    source.pages[get_facts_url(CIK)] = json.dumps(make_document([*TEST_LINES, RESTATED])).encode()
    client = source.connect(cfg, con)
    companies.load_companies(con, client)
    facts.load(con, client, ["TEST"])
    return con


def list_cells(statements: dict[str, Any]) -> list[dict[str, Any]]:
    lines = [*statements["income"], *statements["cash_flow"], *statements["balance"]]
    return [cell for line in [*lines, *statements["other"]] for cell in line["cells"]]


def list_accessions(con: duckdb.DuckDBPyConnection, statements: dict[str, Any]) -> set[str]:
    ids = {fact_id for cell in list_cells(statements) for fact_id in cell["ids"]}
    return {fact.accession for fact in (facts.get_fact(con, i) for i in ids) if fact is not None}


class TestStatementsRoute:
    def test_returns_statements_of_store_when_ticker_is_loaded(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        as_of = dt.date(2025, 3, 10)
        expected = facts.get_statements(stocked, "TEST", freq="quarter", as_of=as_of, n=4)

        response = api.get("/facts/TEST", params={"freq": "quarter", "n": 4, "as_of": "2025-03-10"})

        revenue = next(line for line in response.json()["income"] if line["metric"] == "revenue")
        assert response.status_code == 200
        assert response.json() == expected.model_dump(mode="json")
        assert [cell["value"] for cell in revenue["cells"]] == [150.0, 130.0, 120.0, 100.0]

    def test_returns_422_when_as_of_is_not_a_date(self, api: TestClient):
        assert api.get("/facts/TEST", params={"as_of": "bad"}).status_code == 422

    def test_returns_404_with_detail_when_ticker_is_unknown(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        response = api.get("/facts/ZZZZ")

        assert response.status_code == 404
        assert "ZZZZ" in response.json()["detail"]

    def test_returns_404_with_not_loaded_message_when_ticker_has_no_facts(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        response = api.get("/facts/OTHER")

        assert response.status_code == 404
        assert response.json() == {"detail": str(companies.NotLoaded("facts", "OTHER"))}


class TestSeriesRoute:
    def test_returns_ttm_values_when_freq_is_ttm(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        response = api.get(
            "/facts/TEST/revenue", params={"freq": "ttm", "n": 2, "as_of": "2025-03-10"}
        )

        assert response.status_code == 200
        assert [item["value"] for item in response.json()["items"]] == [450.0, 500.0]

    @pytest.mark.parametrize(
        ("as_of", "expected"),
        [("2025-08-19", (120.0, "2024-08-20")), ("2025-08-20", (118.0, "2025-08-20"))],
    )
    def test_returns_value_known_on_as_of_when_q2_revenue_was_restated(
        self,
        restated: duckdb.DuckDBPyConnection,
        api: TestClient,
        as_of: str,
        expected: tuple[float, str],
    ):
        response = api.get("/facts/TEST/revenue", params={"freq": "quarter", "as_of": as_of})

        [q2] = [item for item in response.json()["items"] if item["period_end"] == "2024-07-31"]
        assert response.status_code == 200
        assert (q2["value"], q2["known_at"]) == expected

    def test_returns_404_with_detail_when_metric_is_unknown(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        response = api.get("/facts/TEST/ebitda")

        assert response.status_code == 404
        assert "ebitda" in response.json()["detail"]


class TestFactRoute:
    def test_returns_stored_fact_when_id_exists(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        value = facts.get_series(stocked, "TEST", "revenue", freq="quarter")[-1]
        fact = facts.get_fact(stocked, value.ids[0])
        assert fact is not None

        response = api.get(f"/fact/{fact.fact_id}")

        assert response.status_code == 200
        assert response.json() == fact.model_dump(mode="json")

    def test_returns_404_with_detail_when_id_is_unknown(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        response = api.get("/fact/0000000000000000")

        assert response.status_code == 404
        assert "0000000000000000" in response.json()["detail"]


class TestMetricsRoute:
    def test_returns_every_metric_of_tag_map_when_called(self, api: TestClient):
        response = api.get("/fact-metrics")

        assert response.status_code == 200
        assert len(response.json()["items"]) == 39
        assert response.json()["items"] == [m.model_dump(mode="json") for m in facts.list_metrics()]


class TestCompanyRoute:
    def test_returns_company_with_sector_etf_when_ticker_is_loaded(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        response = api.get("/companies/TEST")

        assert response.status_code == 200
        assert response.json()["cik"] == CIK
        assert response.json()["sector_etf"] == "XLE"

    def test_returns_404_when_ticker_is_unknown(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        assert api.get("/companies/ZZZZ").status_code == 404


class TestPricesRoute:
    def test_returns_bars_from_start_date_when_start_is_set(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        response = api.get("/prices/TEST", params={"start": "2024-06-10"})

        items = response.json()["items"]
        assert response.status_code == 200
        assert len(items) == 5
        assert items[0]["bar_id"] == "price:TEST:2024-06-10"
        assert items[0]["volume"] == 1000

    def test_hides_later_bars_when_as_of_is_set(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        items = api.get("/prices/TEST", params={"as_of": "2024-06-07"}).json()["items"]

        assert len(items) == 5
        assert items[-1]["bar_id"] == "price:TEST:2024-06-07"

    def test_returns_upper_case_ids_when_ticker_is_lower_case(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        items = api.get("/prices/test").json()["items"]

        assert {item["ticker"] for item in items} == {"TEST"}
        assert items[0]["bar_id"] == "price:TEST:2024-06-03"

    def test_returns_404_with_not_loaded_message_when_ticker_has_no_prices(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        response = api.get("/prices/OTHER")

        assert response.status_code == 404
        assert response.json() == {"detail": str(companies.NotLoaded("prices", "OTHER"))}


class TestMacroRoute:
    def test_returns_points_when_series_is_loaded(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        response = api.get("/macro/us10y")

        items = response.json()["items"]
        assert response.status_code == 200
        assert len(items) == 3
        assert items[0]["point_id"] == "macro:us10y:2024-06-03"
        assert items[0]["value"] == pytest.approx(0.0441)

    def test_hides_points_not_yet_known_when_as_of_is_set(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        items = api.get("/macro/us10y", params={"as_of": "2024-06-04"}).json()["items"]

        assert [item["point_id"] for item in items] == ["macro:us10y:2024-06-03"]


class TestCoverageRoute:
    def test_returns_status_per_metric_when_ticker_is_set(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        response = api.get("/coverage", params={"ticker": "TEST"})

        items = {item["metric"]: item for item in response.json()["items"]}
        assert response.status_code == 200
        assert len(items) == 39
        assert items["revenue"]["status"] == "ok"
        assert items["revenue"]["periods_found"] == 12

    def test_covers_universe_when_ticker_is_missing(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        items = api.get("/coverage").json()["items"]

        assert {item["ticker"] for item in items} == {"TEST", "TESTB", "OTHER"}

    def test_returns_404_when_ticker_is_unknown(
        self, stocked: duckdb.DuckDBPyConnection, api: TestClient
    ):
        assert api.get("/coverage", params={"ticker": "ZZZZ"}).status_code == 404


@pytest.mark.parametrize(
    "path",
    [
        "/companies/TEST",
        "/facts/TEST",
        "/facts/TEST/revenue",
        "/prices/TEST",
        "/macro/us10y",
        "/coverage",
    ],
)
def test_read_route_returns_404_and_fetches_nothing_when_store_is_empty(
    loader: TestClient, source: Web, path: str
):
    response = loader.get(path)

    assert response.status_code == 404
    assert source.list_urls() == []


class TestLoadRoute:
    def test_loads_facts_through_real_client_when_source_is_facts(
        self, loader: TestClient, source: Web
    ):
        response = loader.post("/load", json={"tickers": ["TEST"], "sources": ["facts"]})

        items = response.json()["items"]
        series = loader.get("/facts/TEST/revenue", params={"freq": "ttm", "n": 1}).json()
        assert response.status_code == 200
        assert [(item["source"], item["key"]) for item in items] == [("facts", "TEST")]
        assert items[0]["rows_added"] > 0
        assert [item["value"] for item in series["items"]] == [500.0]
        assert get_facts_url(CIK) in source.list_urls()

    def test_skips_other_sources_when_only_facts_is_requested(
        self, loader: TestClient, source: Web
    ):
        loader.post("/load", json={"tickers": ["TEST"], "sources": ["facts"]})

        assert macro.FRED_URL not in source.list_urls()
        assert loader.get("/prices/TEST").status_code == 404

    def test_returns_200_with_error_result_and_loads_next_ticker_when_first_answers_404(
        self, loader: TestClient
    ):
        response = loader.post("/load", json={"tickers": ["OTHER", "TEST"], "sources": ["facts"]})

        items = response.json()["items"]
        assert response.status_code == 200
        assert [(item["key"], item["warnings"]) for item in items] == [
            ("OTHER", ["error:not_found"]),
            ("TEST", []),
        ]
        assert items[0]["rows_added"] == 0
        assert items[1]["rows_added"] > 0

    def test_returns_502_with_message_when_load_raises_bad_body(
        self, loader: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        def fail(*args: Any, **kwargs: Any) -> None:
            raise fetch.BadBody("https://example.com/x")

        monkeypatch.setattr(facts, "load", fail)

        response = loader.post("/load", json={"tickers": ["TEST"], "sources": ["facts"]})

        assert response.status_code == 502
        assert response.json()["detail"].startswith("the body of https://example.com/x")

    def test_returns_200_with_unknown_ticker_result_when_ticker_is_unknown(
        self, loader: TestClient
    ):
        response = loader.post("/load", json={"tickers": ["ZZZZ"], "sources": ["facts"]})

        assert response.status_code == 200
        assert response.json()["items"][0]["warnings"] == ["error:unknown_ticker"]

    def test_returns_500_naming_field_without_value_when_fred_key_is_unset(
        self, config: Config, source: Web, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(fetch, "connect", source.connect)
        fred = config.fred.model_copy(update={"api_key_env": "zq-made-up-key"})
        api = TestClient(create_app(config.model_copy(update={"fred": fred})))

        response = api.post("/load", json={"tickers": [], "sources": ["macro"]})

        detail = response.json()["detail"]
        assert response.status_code == 500
        assert detail.startswith("The server configuration is wrong.")
        assert "fred.api_key_env" in detail
        assert "zq-made-up-key" not in response.text

    def test_returns_422_when_source_is_unknown(self, api: TestClient):
        assert api.post("/load", json={"tickers": [], "sources": ["news"]}).status_code == 422


class TestLoadChain:
    def test_hides_annual_filing_when_as_of_is_day_before_it_is_filed(
        self, chained: duckdb.DuckDBPyConnection, api: TestClient
    ):
        annual = FILINGS["fy_2025"]

        before = api.get("/facts/TEST", params={"n": 4, "as_of": "2025-03-09"}).json()
        after = api.get("/facts/TEST", params={"n": 4, "as_of": "2025-03-10"}).json()

        assert before["periods"][0]["label"] == "FY2025Q3"
        assert after["periods"][0]["label"] == "FY2025Q4"
        assert annual.accession not in list_accessions(chained, before)
        assert annual.accession in list_accessions(chained, after)

    def test_shows_only_known_facts_when_read_as_of_date(self, chained: duckdb.DuckDBPyConnection):
        as_of = dt.date(2025, 3, 9)
        statements = facts.get_statements(chained, "TEST", freq="quarter", as_of=as_of, n=8)
        ids = {i for cell in list_cells(statements.model_dump(mode="json")) for i in cell["ids"]}
        known = [fact.known_at for fact in (facts.get_fact(chained, i) for i in ids) if fact]

        assert known
        assert max(known) <= as_of

    def test_hides_later_bars_and_points_when_as_of_is_set(
        self, chained: duckdb.DuckDBPyConnection
    ):
        bars = prices.get_prices(chained, "TEST", as_of=dt.date(2024, 6, 7))
        points = macro.get_series(chained, "us10y", as_of=dt.date(2024, 6, 5))

        assert max(bars["date"]) == dt.date(2024, 6, 7)
        assert list(points["known_at"]) == [dt.date(2024, 6, 4), dt.date(2024, 6, 5)]

    def test_flips_sign_on_read_and_keeps_filed_value_when_tag_sign_is_negative(
        self, chained: duckdb.DuckDBPyConnection, api: TestClient
    ):
        items = api.get(
            "/facts/TEST/working_capital_change", params={"freq": "quarter", "as_of": "2025-03-10"}
        ).json()["items"]
        first = next(item for item in items if item["fiscal_label"] == "FY2025Q1")

        fact = api.get(f"/fact/{first['ids'][0]}").json()

        assert first["value"] == -25.0
        assert fact["value"] == 25.0
        assert fact["accession"] == FILINGS["q1_2025"].accession
