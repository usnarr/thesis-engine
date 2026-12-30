import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb
import pytest
from web import Web

from thesischeck import companies
from thesischeck.companies import SEC_TICKERS_URL, NotLoaded, UnknownTicker
from thesischeck.config import Config, Sectors
from thesischeck.fetch import BadBody, Client

SEC_ROWS = [
    {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
    {"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"},
    {"cik_str": 1652044, "ticker": "GOOG", "title": "Alphabet Inc."},
    {"cik_str": 1652044, "ticker": "GOOGL", "title": "Alphabet Inc."},
    {"cik_str": 111, "ticker": "ACMA", "title": "Acme Corp"},
    {"cik_str": 222, "ticker": "ACMB", "title": "ACME Holdings Inc"},
    {"cik_str": 70858, "ticker": "BAC", "title": "BANK OF AMERICA CORP /DE/"},
]
BAD_BODIES = [
    *(b'{"message": "Rate limited"}', b"{}", b"[]", b'"busy"', b"null", b"5", b"<html>"),
    b"[" * 200_000 + b"]" * 200_000,
]


def connect(web: Web, cfg: Config, rows: list[dict[str, Any]], etf: str = "XLK") -> Client:
    web.pages[SEC_TICKERS_URL] = json.dumps({str(i): row for i, row in enumerate(rows)}).encode()
    mapped = cfg.model_copy(update={"sectors": Sectors(etf={"Information Technology": etf})})
    return web.connect(mapped)


@pytest.fixture
def universe_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "universe.csv"
    path.write_text(
        "ticker,sector\nNVDA,Information Technology\nMSFT,Information Technology\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(companies, "UNIVERSE_PATH", path)
    return path


@pytest.fixture
def fake(web: Web, cfg: Config) -> Client:
    return connect(web, cfg, SEC_ROWS)


@pytest.fixture
def loaded(con: duckdb.DuckDBPyConnection, fake: Client, universe_file: Path) -> None:
    companies.load_companies(con, fake)


@pytest.mark.usefixtures("loaded")
class TestGetCompany:
    def test_returns_padded_cik_when_ticker_is_lower_case(self, con: duckdb.DuckDBPyConnection):
        company = companies.get_company(con, "nvda")

        assert company.ticker == "NVDA"
        assert company.cik == "0001045810"

    def test_raises_unknown_ticker_when_ticker_is_not_listed(self, con: duckdb.DuckDBPyConnection):
        with pytest.raises(UnknownTicker):
            companies.get_company(con, "ZZZZ")

    def test_returns_equal_cik_when_company_has_two_share_classes(
        self, con: duckdb.DuckDBPyConnection
    ):
        assert companies.get_company(con, "GOOG").cik == companies.get_company(con, "GOOGL").cik

    def test_sets_sector_etf_when_ticker_is_in_universe(self, con: duckdb.DuckDBPyConnection):
        company = companies.get_company(con, "NVDA")

        assert company.in_universe
        assert company.sector == "Information Technology"
        assert company.sector_etf == "XLK"

    def test_leaves_sector_empty_when_ticker_is_not_in_universe(
        self, con: duckdb.DuckDBPyConnection
    ):
        company = companies.get_company(con, "GOOG")

        assert not company.in_universe
        assert company.sector is None
        assert company.sector_etf is None


def test_raises_not_loaded_when_companies_table_is_empty(con: duckdb.DuckDBPyConnection):
    with pytest.raises(NotLoaded):
        companies.get_company(con, "NVDA")
    with pytest.raises(NotLoaded):
        companies.get_universe(con)


@pytest.mark.usefixtures("loaded")
class TestFindCompany:
    @pytest.mark.parametrize("name", ["Nvidia", "NVIDIA Corporation", "nvidia corp."])
    def test_finds_nvda_when_name_differs_in_case_or_legal_suffix(
        self, con: duckdb.DuckDBPyConnection, name: str
    ):
        company = companies.find_company(con, name)

        assert company is not None
        assert company.ticker == "NVDA"
        assert company.sector_etf == "XLK"

    def test_returns_first_ticker_when_one_cik_has_two_tickers(
        self, con: duckdb.DuckDBPyConnection
    ):
        company = companies.find_company(con, "Alphabet")

        assert company is not None
        assert company.ticker == "GOOG"

    def test_returns_none_when_two_ciks_match(self, con: duckdb.DuckDBPyConnection):
        assert companies.find_company(con, "Acme") is None

    def test_returns_none_when_name_is_misspelled(self, con: duckdb.DuckDBPyConnection):
        assert companies.find_company(con, "Nvidea") is None

    def test_finds_company_when_stored_name_ends_in_a_state_marker(
        self, con: duckdb.DuckDBPyConnection
    ):
        company = companies.find_company(con, "Bank of America")

        assert company is not None
        assert company.ticker == "BAC"

    def test_finds_company_when_name_is_a_former_name_in_aliases(
        self, con: duckdb.DuckDBPyConnection
    ):
        con.execute(
            "UPDATE companies SET aliases = ? WHERE ticker = 'MSFT'", ['["Old Micro Inc."]']
        )

        company = companies.find_company(con, "old micro")

        assert company is not None
        assert company.ticker == "MSFT"
        assert company.aliases == ["Old Micro Inc."]


class TestUniverse:
    def test_returns_sorted_members_when_file_lists_nvda_and_msft(
        self, con: duckdb.DuckDBPyConnection, loaded: None
    ):
        assert companies.get_universe(con) == ["MSFT", "NVDA"]

    def test_updates_membership_when_universe_file_changes(
        self, con: duckdb.DuckDBPyConnection, fake: Client, universe_file: Path
    ):
        companies.load_companies(con, fake)
        universe_file.write_text("ticker,sector\nGOOG,Information Technology\n", encoding="utf-8")

        companies.load_companies(con, fake)

        assert companies.get_universe(con) == ["GOOG"]
        assert companies.get_company(con, "NVDA").sector is None


class TestLoad:
    def test_adds_zero_rows_when_load_runs_twice(
        self, con: duckdb.DuckDBPyConnection, fake: Client, universe_file: Path
    ):
        first = companies.load_companies(con, fake)
        second = companies.load_companies(con, fake)

        assert first.rows_added == len(SEC_ROWS)
        assert second.rows_added == 0
        assert second.rows_total == len(SEC_ROWS)

    def test_keeps_aliases_when_load_runs_again(
        self, con: duckdb.DuckDBPyConnection, fake: Client, universe_file: Path
    ):
        companies.load_companies(con, fake)
        con.execute(
            "UPDATE companies SET aliases = ?, sic = '3674' WHERE ticker = 'NVDA'", ['["X"]']
        )

        companies.load_companies(con, fake)

        company = companies.get_company(con, "NVDA")
        assert company.aliases == ["X"]
        assert company.sic == "3674"

    def test_skips_load_when_rows_are_younger_than_max_age(
        self, con: duckdb.DuckDBPyConnection, fake: Client, universe_file: Path, web: Web
    ):
        companies.load_companies(con, fake)

        result = companies.load_companies(con, fake, max_age=timedelta(days=1))

        assert result.skipped
        assert result.rows_added == 0
        assert web.list_urls() == [SEC_TICKERS_URL]

    def test_counts_dropped_rows_when_sec_list_is_malformed(
        self, con: duckdb.DuckDBPyConnection, universe_file: Path, web: Web, cfg: Config
    ):
        rows = [*SEC_ROWS, {"ticker": "BAD"}, {"cik_str": 5, "ticker": "NVDA", "title": "Dup"}]

        result = companies.load_companies(con, connect(web, cfg, rows))

        assert result.dropped == {"bad_row": 1, "duplicate_ticker": 1}
        assert companies.get_company(con, "NVDA").name == "NVIDIA CORP"

    def test_counts_universe_ticker_when_sec_list_lacks_it(
        self, con: duckdb.DuckDBPyConnection, universe_file: Path, fake: Client
    ):
        universe_file.write_text("ticker,sector\nNVDA,Energy\nQQQQ,Energy\n", encoding="utf-8")

        result = companies.load_companies(con, fake)

        assert result.dropped == {"universe_not_in_sec": 1}

    def test_fetches_again_when_list_changes_and_load_has_no_max_age(
        self, con: duckdb.DuckDBPyConnection, fake: Client, universe_file: Path, web: Web
    ):
        companies.load_companies(con, fake)
        connect(web, fake.cfg, [*SEC_ROWS, {"cik_str": 333, "ticker": "NEW", "title": "New"}])
        web.pass_days(30)

        result = companies.load_companies(con, fake)

        assert web.list_urls() == [SEC_TICKERS_URL, SEC_TICKERS_URL]
        assert result.rows_added == 1
        assert companies.get_company(con, "NEW").name == "New"

    def test_fetches_again_when_stored_load_is_older_than_max_age(
        self, con: duckdb.DuckDBPyConnection, fake: Client, universe_file: Path, web: Web
    ):
        day = timedelta(days=1)
        companies.load_companies(con, fake, max_age=day)
        web.pass_days(2)

        result = companies.load_companies(con, fake, max_age=day)

        assert not result.skipped
        assert web.list_urls() == [SEC_TICKERS_URL, SEC_TICKERS_URL]

    def test_fetches_again_when_cached_response_is_older_than_max_age(
        self, con: duckdb.DuckDBPyConnection, fake: Client, universe_file: Path, web: Web
    ):
        companies.load_companies(con, fake)
        web.pass_days(0.5)
        companies.load_companies(con, fake)
        assert len(web.requests) == 1
        web.pass_days(0.75)

        result = companies.load_companies(con, fake, max_age=timedelta(days=1))

        assert not result.skipped
        assert len(web.requests) == 2

    @pytest.mark.parametrize("body", BAD_BODIES)
    def test_keeps_rows_and_caches_nothing_when_body_has_no_company(
        self,
        con: duckdb.DuckDBPyConnection,
        fake: Client,
        universe_file: Path,
        web: Web,
        body: bytes,
    ):
        companies.load_companies(con, fake)
        good = web.pages[SEC_TICKERS_URL]
        web.pages[SEC_TICKERS_URL] = body
        web.pass_days(2)

        with pytest.raises(BadBody):
            companies.load_companies(con, fake)

        assert companies.get_universe(con) == ["MSFT", "NVDA"]
        web.pages[SEC_TICKERS_URL] = good
        companies.load_companies(con, fake)
        assert len(web.requests) == 3

    def test_updates_membership_from_cache_when_universe_changes_within_max_age(
        self, con: duckdb.DuckDBPyConnection, fake: Client, universe_file: Path, web: Web
    ):
        day = timedelta(days=1)
        companies.load_companies(con, fake, max_age=day)
        universe_file.write_text("ticker,sector\nGOOG,Information Technology\n", encoding="utf-8")

        result = companies.load_companies(con, fake, max_age=day)

        assert not result.skipped
        assert companies.get_universe(con) == ["GOOG"]
        assert web.list_urls() == [SEC_TICKERS_URL]

    def test_keeps_stored_universe_when_load_fails_inside_the_write(
        self,
        con: duckdb.DuckDBPyConnection,
        fake: Client,
        universe_file: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        companies.load_companies(con, fake)
        universe_file.write_text("ticker,sector\nGOOG,Information Technology\n", encoding="utf-8")

        def break_load(*args: object) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(companies, "write_load", break_load)
        with pytest.raises(KeyboardInterrupt):
            companies.load_companies(con, fake)

        assert companies.get_universe(con) == ["MSFT", "NVDA"]
        assert companies.get_company(con, "NVDA").sector == "Information Technology"

    def test_sends_edgar_user_agent_when_list_is_fetched(
        self, con: duckdb.DuckDBPyConnection, fake: Client, universe_file: Path, web: Web
    ):
        companies.load_companies(con, fake)

        assert web.requests[0].headers["User-Agent"] == fake.cfg.edgar.user_agent


@pytest.mark.parametrize("body", BAD_BODIES)
def test_parse_raises_value_error_when_body_has_no_company(body: bytes):
    with pytest.raises(ValueError):
        companies.parse_sec_rows(body, {})


@pytest.mark.parametrize(
    "cik",
    [
        "Infinity",
        "-Infinity",
        "NaN",
        "1e999",
        "-5",
        "0",
        "9" * 11,
        "1" + "0" * 10,
        "true",
        "1.9",
        '"1_0"',
        '" 12"',
        '"\u0663\u0662"',
        "null",
    ],
)
def test_parse_drops_row_when_cik_is_not_a_number_of_up_to_ten_digits(cik: str):
    body = f"""[
        {{"cik_str": {cik}, "ticker": "BAD", "title": "Bad Corp"}},
        {{"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"}}
    ]"""
    dropped: dict[str, int] = {}

    found = companies.parse_sec_rows(body.encode(), dropped)

    assert found == {"MSFT": ("0000789019", "MICROSOFT CORP")}
    assert dropped == {"bad_row": 1}


@pytest.mark.parametrize("cik", ["789019", '"789019"', '"0000789019"'])
def test_parse_pads_cik_to_ten_digits_when_cik_is_a_number_or_a_digit_string(cik: str):
    body = f'[{{"cik_str": {cik}, "ticker": "MSFT", "title": "MICROSOFT CORP"}}]'

    found = companies.parse_sec_rows(body.encode(), {})

    assert found == {"MSFT": ("0000789019", "MICROSOFT CORP")}


def test_takes_etf_from_latest_load_when_config_of_the_loads_differs(
    con: duckdb.DuckDBPyConnection, universe_file: Path, web: Web, cfg: Config
):
    companies.load_companies(con, connect(web, cfg, SEC_ROWS, etf="XLK"))
    companies.load_companies(con, connect(web, cfg, SEC_ROWS, etf="VGT"))

    assert companies.get_company(con, "NVDA").sector_etf == "VGT"
