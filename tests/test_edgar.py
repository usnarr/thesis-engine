import json
import zipfile
from datetime import timedelta
from pathlib import Path

import duckdb
import pytest
from web import Web, get_facts_url, get_submissions_url

from thesischeck import companies, edgar, store
from thesischeck.companies import SEC_TICKERS_URL, UnknownTicker
from thesischeck.config import Config
from thesischeck.fetch import BadBody, Client, NotFound

FIXTURES = Path(__file__).parent / "fixtures" / "edgar"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json"


@pytest.fixture
def universe_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "universe.csv"
    path.write_text("ticker,sector\nMSFT,Information Technology\n", encoding="utf-8")
    monkeypatch.setattr(companies, "UNIVERSE_PATH", path)
    return path


@pytest.fixture
def sec(web: Web, cfg: Config, universe_file: Path) -> Client:
    web.pages[SEC_TICKERS_URL] = (FIXTURES / "company_tickers.json").read_bytes()
    web.pages[FACTS_URL] = (FIXTURES / "companyfacts_sample.json").read_bytes()
    return web.connect(cfg)


def test_get_returns_body_with_edgar_user_agent_when_called(sec: Client, web: Web) -> None:
    body = edgar.get(sec, FACTS_URL)

    assert body == (FIXTURES / "companyfacts_sample.json").read_bytes()
    assert web.requests[0].headers["User-Agent"] == sec.cfg.edgar.user_agent


def test_get_sends_again_when_cache_is_older_than_max_age(sec: Client, web: Web) -> None:
    edgar.get(sec, FACTS_URL, max_age=timedelta(hours=1))
    web.pass_days(1)

    edgar.get(sec, FACTS_URL, max_age=timedelta(hours=1))

    assert web.list_urls() == [FACTS_URL, FACTS_URL]


def test_get_cik_returns_padded_cik_when_ticker_listed(
    con: duckdb.DuckDBPyConnection, sec: Client, web: Web
) -> None:
    assert edgar.get_cik(con, sec, "NVDA") == "0001045810"
    assert web.list_urls() == [SEC_TICKERS_URL]


def test_get_cik_makes_one_call_when_ticker_case_differs(
    con: duckdb.DuckDBPyConnection, sec: Client, web: Web
) -> None:
    first = edgar.get_cik(con, sec, "nvda")
    second = edgar.get_cik(con, sec, "NVDA")

    assert first == second == "0001045810"
    assert len(web.requests) == 1


def test_get_cik_writes_rows_of_load_companies_when_ticker_misses(
    con: duckdb.DuckDBPyConnection, sec: Client, config: Config
) -> None:
    edgar.get_cik(con, sec, "NVDA")
    other = store.connect(config.store_path.with_name("other.duckdb"))
    companies.load_companies(other, sec)

    query = f"SELECT {companies.COLUMNS} FROM companies ORDER BY ticker"
    rows = con.execute(query).fetchall()
    assert rows == other.execute(query).fetchall()
    assert ("MSFT", True) in [(row[0], row[7]) for row in rows]
    other.close()


def test_get_cik_raises_unknown_ticker_when_ticker_not_listed(
    con: duckdb.DuckDBPyConnection, sec: Client
) -> None:
    with pytest.raises(UnknownTicker):
        edgar.get_cik(con, sec, "ZZZZ")


def test_get_cik_skips_second_list_download_when_list_loaded_today(
    con: duckdb.DuckDBPyConnection, sec: Client, web: Web
) -> None:
    edgar.get_cik(con, sec, "NVDA")

    with pytest.raises(UnknownTicker):
        edgar.get_cik(con, sec, "ZZZZ")
    assert web.list_urls() == [SEC_TICKERS_URL]


def test_get_returns_body_when_page_is_a_filing_and_not_json(sec: Client, web: Web) -> None:
    url = "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000001/filing.htm"
    web.pages[url] = b"<html><body>Annual report</body></html>"

    body = edgar.get(sec, url)

    assert body == b"<html><body>Annual report</body></html>"
    assert web.requests[0].headers["User-Agent"] == sec.cfg.edgar.user_agent


def test_get_submissions_raises_bad_body_and_fetches_again_when_body_is_not_an_object(
    sec: Client, web: Web
) -> None:
    url = get_submissions_url("0001045810")
    web.pages[url] = b"<html>busy</html>"

    for _ in range(2):
        with pytest.raises(BadBody, match="does not parse"):
            edgar.get_submissions(sec, "0001045810")

    assert web.list_urls() == [url, url]


def test_get_company_facts_returns_document_when_cik_found(sec: Client, web: Web) -> None:
    doc = edgar.get_company_facts(sec, "0001045810")

    assert web.list_urls() == [FACTS_URL]
    assert doc["entityName"] == "NVIDIA CORP"


def test_get_company_facts_pads_cik_when_short(sec: Client, web: Web) -> None:
    edgar.get_company_facts(sec, "1045810")

    assert web.list_urls() == [get_facts_url("1045810")] == [FACTS_URL]


def test_get_company_facts_makes_one_call_when_called_twice(sec: Client, web: Web) -> None:
    edgar.get_company_facts(sec, "0001045810")
    edgar.get_company_facts(sec, "0001045810")

    assert len(web.requests) == 1


def test_get_company_facts_raises_not_found_when_server_answers_404(sec: Client) -> None:
    with pytest.raises(NotFound):
        edgar.get_company_facts(sec, "0000000001")


@pytest.mark.parametrize(
    "body",
    [b"<html>busy</html>", b"[1, 2]", b'{"a":' * 200_000 + b"1" + b"}" * 200_000],
    ids=["HTML", "list", "deep object"],
)
def test_get_company_facts_raises_bad_body_and_fetches_again_when_body_is_not_an_object(
    sec: Client, web: Web, body: bytes
) -> None:
    web.pages[FACTS_URL] = body

    for _ in range(2):
        with pytest.raises(BadBody, match="does not parse"):
            edgar.get_company_facts(sec, "0001045810")

    assert web.list_urls() == [FACTS_URL, FACTS_URL]


def test_get_submissions_requests_submissions_url_when_cik_given(sec: Client, web: Web) -> None:
    url = get_submissions_url("0001045810")
    web.pages[url] = json.dumps({"sic": "3674"}).encode()

    doc = edgar.get_submissions(sec, "0001045810")

    assert web.list_urls() == [url]
    assert doc["sic"] == "3674"


@pytest.fixture
def bulk(tmp_path: Path) -> Path:
    path = tmp_path / "companyfacts.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for cik in ("0001045810", "0000789019", "0001652044"):
            archive.writestr(f"CIK{cik}.json", json.dumps({"cik": int(cik)}))
    return path


def test_read_bulk_yields_two_pairs_when_two_ciks_asked(bulk: Path) -> None:
    pairs = list(edgar.read_bulk(bulk, ["0001045810", "0000789019"]))

    assert pairs == [("0001045810", {"cik": 1045810}), ("0000789019", {"cik": 789019})]


def test_read_bulk_skips_cik_when_not_in_archive(bulk: Path) -> None:
    pairs = list(edgar.read_bulk(bulk, ["0001045810", "0000000001"]))

    assert [cik for cik, _ in pairs] == ["0001045810"]


def test_read_bulk_raises_bad_body_naming_the_member_when_member_is_not_json(
    bulk: Path,
) -> None:
    with zipfile.ZipFile(bulk, "a") as archive:
        archive.writestr("CIK0000000002.json", "not json")

    with pytest.raises(BadBody, match=r"CIK0000000002\.json.*Download the bulk archive again"):
        list(edgar.read_bulk(bulk, ["0000000002"]))
