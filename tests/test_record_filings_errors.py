import getpass
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from filing_site import (
    AGENT,
    CIKS,
    EMAIL,
    MANIFEST,
    Harness,
    list_files,
    make_body,
    read_manifest,
)
from fixtures import record_filings
from rows import make_sec_list
from test_recorded_filings import find_set_problems
from web import Web, get_submissions_url

from thesischeck import companies, edgar, fetch
from thesischeck.config import CONFIG_ENV, load_config

LABELS = {
    "ticker list": "SEC ticker list: ",
    "submissions": "MSFT submissions: ",
    "10-K": "MSFT 10-K 1: ",
    "10-Q": "MSFT 10-Q 1: ",
    "8-K": "MSFT 8-K 1: ",
    "index": "MSFT 8-K 1 index: ",
    "exhibit": "MSFT 8-K 1 exhibit 1: ",
}
PAGE_KINDS = list(LABELS)
# A URL, a file name, a CIK, an accession number or a date.
SERVER_TEXT = re.compile(r"://|\.htm|\d{6}|\d{4}-\d\d")


@pytest.fixture
def harness(tmp_path: Path, web: Web, monkeypatch: pytest.MonkeyPatch) -> Harness:
    return Harness(tmp_path, web, monkeypatch)


def check_one_line_error(
    harness: Harness, capsys: pytest.CaptureFixture[str], *expected: str
) -> None:
    assert harness.run() == 1
    [line] = capsys.readouterr().err.splitlines()
    assert [text for text in expected if text not in line] == []
    assert SERVER_TEXT.search(line) is None
    assert list_files(harness.root) == []


def test_names_ticker_when_sec_list_does_not_hold_it(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    rows = [(ticker, cik, ticker) for ticker, cik in CIKS.items() if ticker != "INTC"]
    harness.web.pages[companies.SEC_TICKERS_URL] = make_sec_list(rows)

    check_one_line_error(harness, capsys, "INTC")


def change_listing(harness: Harness, change: Callable[[dict[str, Any]], object]) -> None:
    """Apply `change` to the submissions page of MSFT."""
    url = get_submissions_url(CIKS["MSFT"])
    page = harness.web.pages[url]
    assert isinstance(page, bytes)
    listing = json.loads(page)
    change(listing)
    harness.web.pages[url] = json.dumps(listing).encode()


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda page: page.pop("cik"), "`cik`"),
        (lambda page: page.pop("filings"), "`filings.recent`"),
        (lambda page: page.update(filings=[]), "`filings.recent`"),
        (lambda page: page["filings"].update(recent=None), "`filings.recent`"),
        *(
            (lambda page, name=name: page["filings"]["recent"].pop(name), f"`{name}`")
            for name in ("form", "filingDate", "accessionNumber", "primaryDocument", "items")
        ),
        (lambda page: page["filings"]["recent"]["filingDate"].pop(), "`filingDate`"),
        (lambda page: page["filings"]["recent"]["form"].insert(0, None), "`filingDate`"),
        (lambda page: page["filings"]["recent"].update(items="2.02"), "`items`"),
    ],
)
def test_names_submissions_page_and_field_when_its_format_differs(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
    change: Callable[[dict[str, Any]], object],
    field: str,
):
    change_listing(harness, change)

    check_one_line_error(harness, capsys, LABELS["submissions"], field)


def test_names_ticker_list_and_fields_when_no_row_has_them(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    harness.web.pages[companies.SEC_TICKERS_URL] = b'{"0": {"symbol": "NVDA", "cik": 1045810}}'

    check_one_line_error(harness, capsys, LABELS["ticker list"], "`ticker`", "`cik_str`")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b'<td scope="row">8-K</td><td scope="row">1000</td>', b'<td scope="row">1000</td>'),
        (b"doc7.htm", b"doc6.htm"),
        (b"<td", b"<div"),
    ],
)
def test_names_index_page_when_no_row_holds_the_primary_document(
    harness: Harness, capsys: pytest.CaptureFixture[str], old: bytes, new: bytes
):
    [release] = harness.site.get_wanted("NVDA", "8-K")
    assert release.document == "doc7.htm"
    page = harness.web.pages[release.index_url]
    assert isinstance(page, bytes)
    assert old in page
    harness.web.pages[release.index_url] = page.replace(old, new)

    check_one_line_error(harness, capsys, "NVDA 8-K 1 index: ", "Type", "`primaryDocument`")


def test_names_index_page_when_exhibit_has_no_link(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    [release] = harness.site.get_wanted("NVDA", "8-K")
    page = harness.web.pages[release.index_url]
    assert isinstance(page, bytes)
    link = f'<a href="{release.folder.removeprefix("https://www.sec.gov")}/release.htm">'
    assert link.encode() in page
    harness.web.pages[release.index_url] = page.replace(link.encode(), b"<a>")

    check_one_line_error(harness, capsys, "NVDA 8-K 1 index: ")


def test_names_index_page_when_it_lists_no_exhibit(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    harness.site.exhibits["MSFT"] = []
    harness.site.publish()

    check_one_line_error(harness, capsys, LABELS["index"], "EX-99", "cache folder")


def test_refuses_empty_agent_when_each_page_is_cached(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    assert harness.run() == 0
    capsys.readouterr()
    harness.root = harness.root.with_name("again")
    harness.write_config(None)

    check_one_line_error(harness, capsys, "edgar.user_agent")


def test_names_page_when_config_is_offline_and_page_is_not_cached(
    harness: Harness, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    with (tmp_path / "recorder.toml").open("a", encoding="utf-8") as config:
        config.write("[fetch]\noffline = true\n")

    check_one_line_error(harness, capsys, LABELS["ticker list"], "`fetch.offline`")
    assert harness.web.requests == []


def test_requests_listing_again_when_cached_listing_is_older_than_a_day(harness: Harness):
    assert harness.run() == 0
    (harness.root / MANIFEST).unlink()
    harness.web.requests.clear()
    harness.web.pass_days(2)

    assert harness.run() == 0

    listings = [get_submissions_url(cik) for cik in CIKS.values()]
    assert sorted(harness.web.list_urls()) == sorted([companies.SEC_TICKERS_URL, *listings])


NOT_FILINGS = {
    "error page": b"<html><head><title>SEC.gov | Request Rate Threshold Exceeded</title></head>"
    b"<body><p>Try again in 10 minutes.</p></body></html>",
    "empty body": b"",
    "blank body": b" \r\n",
}


# The only digits are in code that a reader does not see.
BUSY = (
    b"<html><head><title>Results 2025</title><style>p {margin: 10px}</style></head><body>"
    b"<!-- <p>node 7</p> --><p class='c1'>Service is busy</p>"
    b"<script>wait(30)</script></body></html>"
)


def get_page_url(harness: Harness, kind: str) -> str:
    [release] = harness.site.get_wanted("MSFT", "8-K")
    return {
        "ticker list": companies.SEC_TICKERS_URL,
        "submissions": get_submissions_url(CIKS["MSFT"]),
        "10-K": harness.site.get_wanted("MSFT", "10-K")[0].url,
        "10-Q": harness.site.get_wanted("MSFT", "10-Q")[0].url,
        "8-K": release.url,
        "index": release.index_url,
        "exhibit": f"{release.folder}/release.htm",
    }[kind]


@pytest.mark.parametrize("kind", PAGE_KINDS)
@pytest.mark.parametrize("body", NOT_FILINGS.values(), ids=NOT_FILINGS)
def test_refuses_page_and_requests_it_again_when_body_is_not_the_page(
    harness: Harness, capsys: pytest.CaptureFixture[str], kind: str, body: bytes
):
    url = get_page_url(harness, kind)
    page = harness.web.pages[url]
    harness.web.pages[url] = body

    check_one_line_error(harness, capsys, LABELS[kind])

    harness.web.pages[url] = page
    assert harness.run() == 0
    assert harness.web.list_urls().count(url) == 2


@pytest.mark.parametrize(
    ("kind", "body"),
    [
        ("submissions", b'{"message": "Service is busy"}'),
        ("index", b"<html><body>Service is busy</body></html>"),
        ("10-K", b"Service is busy"),
        ("10-Q", b"Service is busy"),
        ("8-K", b"Service is busy"),
        ("exhibit", b"Service is busy, reference 18"),
        ("10-K", BUSY),
        ("10-Q", BUSY),
        ("8-K", BUSY),
        ("exhibit", BUSY),
    ],
)
def test_requests_page_again_when_body_without_error_title_is_not_the_page(
    harness: Harness, capsys: pytest.CaptureFixture[str], kind: str, body: bytes
):
    url = get_page_url(harness, kind)
    page = harness.web.pages[url]
    harness.web.pages[url] = body

    check_one_line_error(harness, capsys, LABELS[kind])

    harness.web.pages[url] = page
    assert harness.run() == 0


@pytest.mark.parametrize("kind", ["10-K", "10-Q", "8-K", "exhibit"])
@pytest.mark.parametrize(
    "title",
    [
        "SEC.gov | Notice",
        "Server error",
        "Access Denied",
        "Threshold exceeded",
        "Undeclared Tool",
        "Service unavailable",
        "Page Not Found",
    ],
)
def test_refuses_page_with_each_needed_word_when_its_title_is_that_of_an_error_page(
    harness: Harness, capsys: pytest.CaptureFixture[str], kind: str, title: str
):
    url = get_page_url(harness, kind)
    head = f"<html><head><title>{title}</title></head>".encode()
    harness.web.pages[url] = make_body(url).replace(b"<html>", head)

    check_one_line_error(harness, capsys, LABELS[kind], "the title is that of an error page")


@pytest.mark.parametrize("kind", PAGE_KINDS)
def test_says_what_to_delete_when_a_wrong_page_is_in_the_cache(
    harness: Harness, tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
):
    url = get_page_url(harness, kind)
    page = harness.web.pages[url]
    harness.web.pages[url] = b"<html><body>Service is busy</body></html>"
    with fetch.connect(load_config()) as client:
        client.get(url, source="edgar")
    harness.web.pages[url] = page

    assert harness.run() == 1

    [line] = capsys.readouterr().err.splitlines()
    assert line.startswith(LABELS[kind])
    assert SERVER_TEXT.search(line) is None
    assert "It comes from the cache" in line
    assert "delete the cache folder beside your config file" in line
    assert tmp_path.name not in line


@pytest.mark.parametrize("kind", ["index", "submissions"])
def test_requests_listing_page_again_when_its_rows_were_wrong(
    harness: Harness, capsys: pytest.CaptureFixture[str], kind: str
):
    url = get_page_url(harness, kind)
    page = harness.web.pages[url]
    assert isinstance(page, bytes)
    harness.web.pages[url] = page.replace(b">EX-99.1<", b">EX-99.A<").replace(b"2.02", b"2;02")
    check_one_line_error(harness, capsys, LABELS[kind], "It is not cached")

    harness.web.pages[url] = page
    assert harness.run() == 0


@pytest.mark.parametrize("kind", PAGE_KINDS)
def test_names_page_when_it_is_larger_than_the_limit(
    harness: Harness, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, kind: str
):
    monkeypatch.setattr(record_filings, "MAX_BYTES", 10_000)
    url = get_page_url(harness, kind)
    page = harness.web.pages[url]
    assert isinstance(page, bytes)
    harness.web.pages[url] = page + b" " * 10_000

    check_one_line_error(harness, capsys, LABELS[kind], "larger than 10000 bytes")


def test_records_page_when_it_has_the_size_of_a_large_filing(harness: Harness):
    url = get_page_url(harness, "10-K")
    harness.web.pages[url] = make_body(url) + b" " * 8 * 1024 * 1024

    assert harness.run() == 0


@pytest.mark.parametrize(
    "piece",
    [
        "<!--",
        "<ix:header",
        "<script",
        "<script>",
        "<tr>",
        "<tr",
        "<td",
        "<title",
        "<a b='",
        "<![x",
        "</",
    ],
)
def test_reads_broken_html_in_linear_time(piece: str):
    accession = "0000050863-25-000007"
    body = f"<html><body>{accession.replace('-', '')}{piece * 20_000}".encode()
    start = time.perf_counter()

    with pytest.raises(ValueError):
        record_filings.check_document(body, "INTC", "10-K")
    with pytest.raises(ValueError, match="no row has the Type"):
        record_filings.read_index(body, accession, "doc7.htm")

    # Measured at 0.03 s or less. A quadratic pattern took 6 to 13 s.
    assert time.perf_counter() - start < 1


def test_loads_no_price_module_when_filings_recorder_is_imported():
    code = (
        "import sys, fixtures.record_filings\n"
        "unwanted = ('golden.record', 'thesischeck.prices', 'yfinance')\n"
        "print([name for name in unwanted if name in sys.modules])"
    )

    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert done.stdout.strip() == "[]", done.stderr


@pytest.mark.parametrize("kind", PAGE_KINDS)
@pytest.mark.parametrize(
    ("target", "shown"),
    [
        ("https://www.sec.gov/moved%0A.htm?q=zq#zq", "another page on sec.gov"),
        ("https://sec.gov/moved.htm", "another page on sec.gov"),
        (f"https://www.sec.gov/blocked/{EMAIL}", "another page on sec.gov"),
        ("https://www.sec.gov/" + "zq" * 4500, "another page on sec.gov"),
        ("https://made-up-zq.sec.gov/", "another page on sec.gov"),
        ("https://other.example.com/moved.htm", "another host"),
        ("https://zqsec.gov/moved.htm", "another host"),
        ("https://sec.gov.example.com/moved.htm", "another host"),
        (f"zqscheme://www.sec.gov/{EMAIL}", "an address that is not a valid http or https URL"),
        ("javascript:alert(1)", "an address that is not a valid http or https URL"),
        ("https://www.sec.gov:zq/", "an address that is not a valid http or https URL"),
    ],
    ids=[
        "sec.gov subdomain",
        "sec.gov",
        "address in path",
        "long path",
        "made-up subdomain",
        "other host",
        "host with the same end",
        "host with the same start",
        "other scheme",
        "javascript",
        "port",
    ],
)
def test_refuses_page_without_following_when_server_redirects(
    harness: Harness, capsys: pytest.CaptureFixture[str], kind: str, target: str, shown: str
):
    url = get_page_url(harness, kind)
    page = harness.web.pages[url]
    assert isinstance(page, bytes)
    harness.web.pages[target] = page
    harness.web.pages[url] = lambda _: httpx.Response(302, headers={"Location": target})

    assert harness.run() == 1
    line = f"{LABELS[kind]}the page redirects to {shown}.\n"
    assert capsys.readouterr().err == line
    assert list_files(harness.root) == []
    assert target not in harness.web.list_urls()

    harness.web.pages[url] = page
    assert harness.run() == 0


def test_refuses_cached_listing_when_it_came_from_another_url(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    url = get_submissions_url(CIKS["MSFT"])
    target = "https://www.sec.gov/moved.json"
    harness.web.pages[target] = harness.web.pages[url]
    harness.web.pages[url] = lambda _: httpx.Response(302, headers={"Location": target})
    with fetch.connect(load_config()) as client:
        edgar.get_submissions(client, CIKS["MSFT"])

    check_one_line_error(harness, capsys, LABELS["submissions"], "another URL", "cache folder")


def test_prints_size_of_each_file_when_run_succeeds(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    assert harness.run() == 0

    lines = capsys.readouterr().out.splitlines()
    for entry in read_manifest(harness.root):
        assert f"{entry.path}  {(harness.root / entry.path).stat().st_size} bytes" in lines


def write_wrong_config(folder: Path, kind: str) -> None:
    path = folder / "recorder.toml"
    line = f'user_agent = "{AGENT}"'
    text = path.read_text(encoding="utf-8")
    assert line in text
    if kind == "missing file":
        path.unlink()
        return
    changed = {
        "misspelt key": text.replace(line, f'user_agnet = "{AGENT}"'),
        "key at top level": f"{line}\n" + text.replace(line, ""),
        "wrong case": text.replace(line, f'User_Agent = "{AGENT}"'),
        "list value": text.replace(line, f'user_agent = ["{AGENT}"]'),
        "section as value": f'edgar = "{AGENT}"\n' + text.partition("[edgar]")[0],
        "path as list": text.replace('store_path = "store.duckdb"', f'store_path = ["{AGENT}"]'),
        "no closing quote": text.replace(line, line[:-1]),
        "agent as key": text.replace(line, f'"{AGENT}" = 1'),
        "agent as table": f'{text}[edgar."{AGENT}"]\n',
        "agent as duplicate table": f'{text}["{AGENT}"]\n["{AGENT}"]\n',
        "agent as each model": re.sub(r'"fake/.*"', f'"{AGENT}"', text),
    }[kind]
    path.write_text(changed, encoding="utf-8")


def name_config_after_user(folder: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Rename the config file, if it exists, and point the variable at the new name."""
    path = folder / "zq-recorder-user"
    if (folder / "recorder.toml").exists():
        (folder / "recorder.toml").rename(path)
    monkeypatch.setenv(CONFIG_ENV, str(path))
    return path


@pytest.mark.parametrize(
    "kind",
    [
        "misspelt key",
        "key at top level",
        "wrong case",
        "list value",
        "section as value",
        "path as list",
        "no closing quote",
        "agent as key",
        "agent as table",
        "agent as duplicate table",
        "agent as each model",
        "missing file",
    ],
)
def test_prints_no_private_string_when_config_is_wrong(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
):
    write_wrong_config(tmp_path, kind)
    path = name_config_after_user(tmp_path, monkeypatch)

    assert harness.run() == 1

    captured = capsys.readouterr()
    printed = captured.out + captured.err
    assert CONFIG_ENV in captured.err
    private = [AGENT, EMAIL, path.name, str(tmp_path), tmp_path.as_posix(), str(Path.home())]
    assert [text for text in private if text.lower() in printed.lower()] == []
    assert harness.web.requests == []


@pytest.mark.parametrize(
    ("agent", "expected"),
    [
        ("Recorder Test", "email"),
        ("Recorder Test example.com", "email"),
        (f"Rec\u00f3rder Test {EMAIL}", "ASCII"),
        (f"Recorder\nTest {EMAIL}", "ASCII"),
    ],
)
def test_refuses_agent_without_request_when_sec_cannot_use_it(
    harness: Harness, capsys: pytest.CaptureFixture[str], agent: str, expected: str
):
    harness.write_config(agent)

    check_one_line_error(harness, capsys, expected)
    assert harness.web.requests == []


def test_names_variable_and_place_when_agent_is_not_set(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    harness.write_config(None)
    path = name_config_after_user(tmp_path, monkeypatch)

    assert harness.run() == 1

    error = capsys.readouterr().err
    assert CONFIG_ENV in error
    assert "outside the repo" in error
    assert path.name not in error


def test_prints_one_line_without_path_when_a_file_cannot_be_written(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    harness.root.write_bytes(b"a file in the place of the folder")

    assert harness.run() == 1

    [line] = capsys.readouterr().err.splitlines()
    assert re.fullmatch(r"Cannot read or write the config, the cache or filings: \w+\.", line)


def test_prints_one_line_when_user_stops_the_run(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    def stop(_: httpx.Request) -> bytes:
        raise KeyboardInterrupt

    harness.web.pages[get_page_url(harness, "10-Q")] = stop

    check_one_line_error(harness, capsys, "Stopped")


def test_names_key_without_request_when_cache_path_holds_a_nul(
    harness: Harness, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    path = tmp_path / "recorder.toml"
    text = path.read_text(encoding="utf-8")
    assert '"cache"' in text
    path.write_text(text.replace('"cache"', r'"ca\u0000che"'), encoding="utf-8")

    assert harness.run() == 1

    error = capsys.readouterr().err
    assert "cache_path" in error
    assert tmp_path.name not in error
    assert harness.web.requests == []


def change_row(harness: Harness, form: str, column: str, value: object) -> None:
    """Set `column` of the wanted MSFT filing of `form` in the listing."""
    accession = harness.site.get_wanted("MSFT", form)[0].accession

    def change(listing: dict[str, Any]) -> None:
        recent = listing["filings"]["recent"]
        recent[column][recent["accessionNumber"].index(accession)] = value

    change_listing(harness, change)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("filingDate", None),
        ("filingDate", "20251124"),
        ("filingDate", "Nov 24, 2025"),
        ("items", ["2.02"]),
        ("items", None),
        ("items", ""),
        ("items", "2.02;9.01"),
        ("items", "2.02 9.01"),
        ("items", "Item 2.02"),
        ("form", None),
        ("form", ["8-K"]),
        ("accessionNumber", 104581025000006),
        ("accessionNumber", "../../other"),
        ("accessionNumber", "10001193125-25-000007"),
        ("accessionNumber", "0001193125-25-0000071"),
        ("primaryDocument", ""),
        ("primaryDocument", ".."),
        ("primaryDocument", "folder/doc.htm"),
    ],
)
def test_names_submissions_page_when_a_row_is_wrong(
    harness: Harness, capsys: pytest.CaptureFixture[str], column: str, value: object
):
    change_row(harness, "8-K", column, value)

    check_one_line_error(harness, capsys, LABELS["submissions"], f"`{column}`")


@pytest.mark.parametrize("items", ["2.02, 9.01", "9.01, 2.02", " 2.02 ,9.01", "7.01,\t2.02 "])
def test_records_newest_results_when_items_hold_white_space(harness: Harness, items: str):
    change_row(harness, "8-K", "items", items)

    assert harness.run() == 0

    [newest] = harness.site.get_wanted("MSFT", "8-K")
    urls = [e.url for e in read_manifest(harness.root) if e.ticker == "MSFT"]
    assert newest.url in urls
    assert find_set_problems(harness.root) == []


def test_ignores_wrong_row_when_its_form_is_not_recorded(harness: Harness):
    def change(listing: dict[str, Any]) -> None:
        recent = listing["filings"]["recent"]
        recent["primaryDocument"][recent["form"].index("NT 10-K")] = ""

    change_listing(harness, change)

    assert harness.run() == 0


@pytest.mark.parametrize(
    "cell", ["EX-99.2&nbsp;", "EX-99.2 CHARTER", "ex-99.2", "EX-99.A", "<b>EX-99.2</b>"]
)
def test_names_index_page_when_exhibit_type_has_another_form(
    harness: Harness, capsys: pytest.CaptureFixture[str], cell: str
):
    [release] = harness.site.get_wanted("NVDA", "8-K")
    page = harness.web.pages[release.index_url]
    assert isinstance(page, bytes)
    assert b">EX-99.2<" in page
    harness.web.pages[release.index_url] = page.replace(b">EX-99.2<", f">{cell}<".encode())

    check_one_line_error(harness, capsys, "NVDA 8-K 1 index: ")


def test_requests_exhibit_from_filing_folder_when_link_names_another_host(harness: Harness):
    [release] = harness.site.get_wanted("NVDA", "8-K")
    page = harness.web.pages[release.index_url]
    assert isinstance(page, bytes)
    link = f"{release.folder.removeprefix('https://www.sec.gov')}/release.htm".encode()
    assert link in page
    harness.web.pages[release.index_url] = page.replace(
        link, b"https://other.example.com/folder/release.htm"
    )

    assert harness.run() == 0

    assert f"{release.folder}/release.htm" in harness.web.list_urls()
    assert "other.example.com" not in {r.url.host for r in harness.web.requests}


def test_refuses_file_when_body_holds_address_in_another_case(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    url = get_page_url(harness, "10-K")
    harness.web.pages[url] = make_body(url) + EMAIL.upper().encode()

    check_one_line_error(harness, capsys, "address")


@pytest.mark.parametrize(
    ("make_text", "kind"),
    [
        (lambda: AGENT, "user agent"),
        (lambda: EMAIL, "address"),
        (getpass.getuser, "user name"),
        (lambda: str(Path.home()), "home path"),
        (lambda: str(Path(__file__).resolve().parents[1]), "repo path"),
    ],
)
@pytest.mark.parametrize("page", ["10-K", "exhibit"])
def test_names_kind_when_page_with_a_number_holds_private_string(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    page: str,
    make_text: Callable[[], str],
    kind: str,
):
    for name in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        monkeypatch.setenv(name, "zq-recorder-user")
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, "/zq-recorder-home")
    url = get_page_url(harness, page)
    harness.web.pages[url] = make_body(url) + make_text().encode()

    check_one_line_error(harness, capsys, "private string", kind)


@pytest.mark.parametrize("kind", PAGE_KINDS)
@pytest.mark.parametrize(("status", "shown"), [(403, "status 403."), (404, "status 404.")])
def test_names_page_when_server_answers_an_error_status(
    harness: Harness, capsys: pytest.CaptureFixture[str], kind: str, status: int, shown: str
):
    url = get_page_url(harness, kind)
    harness.web.pages[url] = lambda _: httpx.Response(status)

    check_one_line_error(harness, capsys, LABELS[kind], shown)


@pytest.mark.parametrize("kind", PAGE_KINDS)
@pytest.mark.parametrize(
    "value",
    [b"\xb2", b"Mon, 05 Jan " + b"9" * 20 + b" 12:00:05 GMT"],
    ids=["superscript digit", "long year"],
)
def test_names_page_when_retry_after_is_not_a_usable_number(
    harness: Harness, capsys: pytest.CaptureFixture[str], kind: str, value: bytes
):
    url = get_page_url(harness, kind)
    harness.web.pages[url] = lambda _: httpx.Response(503, headers={b"Retry-After": value})

    check_one_line_error(harness, capsys, LABELS[kind], "status 503.")


@pytest.mark.parametrize("kind", PAGE_KINDS)
def test_names_page_when_json_is_nested_too_deep(
    harness: Harness, capsys: pytest.CaptureFixture[str], kind: str
):
    harness.web.pages[get_page_url(harness, kind)] = b"[" * 200_000 + b"]" * 200_000

    check_one_line_error(harness, capsys, LABELS[kind], "It is not cached.")


def test_names_ticker_list_when_each_cik_is_infinite(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    body = b'[{"cik_str": Infinity, "ticker": "MSFT", "title": "Microsoft"}]'
    harness.web.pages[companies.SEC_TICKERS_URL] = body

    check_one_line_error(harness, capsys, LABELS["ticker list"], "It is not cached.")


def test_numbers_filings_and_exhibits_when_one_is_not_the_first(
    harness: Harness, capsys: pytest.CaptureFixture[str]
):
    [release] = harness.site.get_wanted("NVDA", "8-K")
    older = harness.site.get_wanted("NVDA", "10-K")[1].url
    page = harness.web.pages.pop(older)
    check_one_line_error(harness, capsys, "NVDA 10-K 2: ")

    harness.web.pages[older] = page
    harness.web.pages.pop(f"{release.folder}/commentary.htm")
    check_one_line_error(harness, capsys, "NVDA 8-K 1 exhibit 2: ")


@pytest.mark.parametrize("kind", ["ticker list", "submissions"])
@pytest.mark.parametrize("body", [b"zq", b'{"a": \xff}', b'{"a": "\\zq"}', b"[1]"])
def test_prints_fixed_text_when_body_is_not_a_json_object(
    harness: Harness, capsys: pytest.CaptureFixture[str], kind: str, body: bytes
):
    harness.web.pages[get_page_url(harness, kind)] = body
    reason = {
        "ticker list": "no row holds `ticker`, `cik_str` and `title`",
        "submissions": "the body is not a JSON object",
    }[kind]

    assert harness.run() == 1
    assert capsys.readouterr().err == f"{LABELS[kind]}{reason}. It is not cached.\n"


@pytest.mark.parametrize("kind", ["10-K", "exhibit"])
def test_prints_fixed_text_when_python_cannot_read_a_number_in_the_page(
    harness: Harness, capsys: pytest.CaptureFixture[str], kind: str
):
    url = get_page_url(harness, kind)
    # Python refuses to convert more than 4300 digits, and its error states the count.
    harness.web.pages[url] = make_body(url).replace(b"</body>", b"&#" + b"9" * 5000 + b";</body>")

    assert harness.run() == 1
    assert capsys.readouterr().err == f"{LABELS[kind]}the page cannot be read. It is not cached.\n"
