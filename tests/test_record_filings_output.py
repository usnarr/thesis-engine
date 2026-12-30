"""No text that a server chose may reach the terminal, a log or a file name of the recorder."""

import json
import logging
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import tracebacks
from filing_site import CIKS, EMAIL, Harness, list_files
from web import Web, get_submissions_url

from thesischeck import companies, fetch
from thesischeck.config import load_config

MARK = "zqmark"
NUMBER = "731647"
DATE = "7316-11-24"
MARKS = (MARK, NUMBER, DATE)
# Each value has the format that the recorder accepts, so it gets into URLs and into the manifest.
RENAMES = {
    "789019": NUMBER,
    "0001193125": f"{NUMBER}0000",
    "2025-11-24": DATE,
    "MSFT Corp": f"{MARK} Corp",
    "release.htm": f"{MARK}.htm",
    "EX-99.1": f"EX-99.{NUMBER}",
}
DOCUMENT = re.compile(r"\bdoc(\d+\.htm)")
KINDS = ["ticker list", "submissions", "10-K", "10-Q", "8-K", "index", "exhibit"]

Answer = Callable[[httpx.Request], httpx.Response]


def rename(text: str) -> str:
    for old, new in RENAMES.items():
        text = text.replace(old, new)
    return DOCUMENT.sub(rf"{MARK}\1", text)


@pytest.fixture
def harness(tmp_path: Path, web: Web, monkeypatch: pytest.MonkeyPatch) -> Harness:
    """Return a site with a marker in each name, number and date that SEC chooses for MSFT."""
    harness = Harness(tmp_path, web, monkeypatch)
    # The bodies are not UTF-8, and latin-1 keeps each byte.
    web.pages = {
        rename(url): rename(page.decode("latin-1")).encode("latin-1")
        for url, page in web.pages.items()
        if isinstance(page, bytes)
    }
    return harness


@pytest.fixture
def check(
    harness: Harness,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> Iterator[Callable[[int], str]]:
    """Return a function that runs the recorder and searches each output for a marker.

    The function returns the text of stderr.
    """
    factory = logging.getLogRecordFactory()
    # The script installs this factory at its start. `httpx` logs the URL of each request.
    logging.setLogRecordFactory(tracebacks.make_record)
    caplog.set_level(logging.DEBUG)

    def run(code: int) -> str:
        capsys.readouterr()
        assert harness.run() == code
        captured = capsys.readouterr()
        assert captured.out + captured.err
        texts = [captured.out, captured.err, caplog.text, *list_files(tmp_path)]
        assert [text for text in texts for mark in MARKS if mark in text.lower()] == []
        return captured.err

    yield run
    logging.setLogRecordFactory(factory)


def get_url(harness: Harness, kind: str) -> str:
    [release] = harness.site.get_wanted("MSFT", "8-K")
    url = {
        "ticker list": companies.SEC_TICKERS_URL,
        "submissions": get_submissions_url(CIKS["MSFT"]),
        "10-K": harness.site.get_wanted("MSFT", "10-K")[0].url,
        "10-Q": harness.site.get_wanted("MSFT", "10-Q")[0].url,
        "8-K": release.url,
        "index": release.index_url,
        "exhibit": f"{release.folder}/release.htm",
    }[kind]
    return rename(url)


def get_body(harness: Harness, kind: str) -> bytes:
    page = harness.web.pages[get_url(harness, kind)]
    assert isinstance(page, bytes)
    return page


def test_shows_no_marker_when_run_succeeds(
    harness: Harness, check: Callable[[int], str], caplog: pytest.LogCaptureFixture
):
    check(0)

    manifest = (harness.root / "manifest.json").read_text(encoding="utf-8")
    assert [mark for mark in MARKS if mark not in manifest] == []
    requested = " ".join(harness.web.list_urls())
    assert MARK in requested
    assert NUMBER in requested
    assert any(record.name == "httpx" for record in caplog.records)


def answer(status: int, body: str = MARK, **headers: str) -> Answer:
    headers = {f"X-{MARK}": MARK, **{k.replace("_", "-"): v for k, v in headers.items()}}
    raw = [(name.encode(), value.encode("latin-1")) for name, value in headers.items()]
    extensions = {"reason_phrase": MARK.encode()}
    return lambda _: httpx.Response(
        status, content=body.encode("latin-1"), headers=raw, extensions=extensions
    )


def break_connection(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError(f"{MARK} {request.url}")


ANSWERS: dict[str, Answer] = {
    "status 403": answer(403),
    "status 404": answer(404),
    "status 500": answer(500),
    "redirect to a path": answer(302, location=f"https://www.sec.gov/{MARK}"),
    "redirect to a subdomain": answer(302, location=f"https://{MARK}.sec.gov/"),
    "redirect to a host": answer(302, location=f"https://{MARK}.example.com/"),
    "redirect to a scheme": answer(302, location=f"{MARK}://www.sec.gov/"),
    "redirect to no URL": answer(302, location=f"https:////[{MARK}]"),
    "redirect without a target": answer(302),
    "size in the header": answer(200, content_length=NUMBER * 3),
    "broken connection": break_connection,
    "text": answer(200),
    "broken JSON": answer(200, f'{{"{MARK}": {MARK}'),
    "broken JSON escape": answer(200, f'{{"{MARK}": "\\{MARK}"}}'),
    "broken UTF-8": answer(200, f'{{"{MARK}": "\xff{MARK}"}}'),
    "JSON object": answer(200, json.dumps({MARK: {MARK: MARK}})),
    "JSON list": answer(200, json.dumps([MARK])),
    "error page": answer(200, f"<html><title>{MARK} error {MARK}</title><body>{MARK}</body>"),
    "form name": answer(200, f"<html><body>Form 10-{MARK} {MARK}</body></html>"),
    "form number": answer(200, f"<html><body>Form {NUMBER}-K {MARK}</body></html>"),
    "long number": answer(200, f"<html><body>{MARK}&#{NUMBER * 1000};</body></html>"),
    "retry time as text": answer(503, retry_after=MARK),
    "retry time with a superscript digit": answer(503, retry_after="\u00b2"),
    "retry time with a long year": answer(
        503, retry_after=f"Mon, 05 Jan {NUMBER * 4} 12:00:05 GMT {MARK}"
    ),
    "size with a superscript digit": answer(200, content_length="\u00b2"),
    "cookie": answer(200, set_cookie=f"{MARK}={MARK}; Domain={MARK}.sec.gov; Max-Age=\u00b2"),
    "unknown encoding": answer(200, content_encoding=MARK),
    "wrong gzip body": answer(200, content_encoding="gzip"),
    "charset": answer(200, content_type=f"text/html; charset={MARK}"),
    "infinite CIK": answer(200, f'[{{"cik_str": Infinity, "ticker": "MSFT", "title": "{MARK}"}}]'),
    "infinite number": answer(200, f'{{"cik": Infinity, "{MARK}": -Infinity}}'),
    "deep JSON": answer(200, "[" * 200_000 + f'"{MARK}"' + "]" * 200_000),
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", ANSWERS)
def test_shows_no_marker_when_an_answer_holds_it(
    harness: Harness, check: Callable[[int], str], kind: str, name: str
):
    harness.web.pages[get_url(harness, kind)] = ANSWERS[name]

    check(1)


@pytest.mark.parametrize("kind", KINDS)
def test_shows_no_marker_when_the_page_is_not_cached_and_config_is_offline(
    harness: Harness, tmp_path: Path, check: Callable[[int], str], kind: str
):
    harness.web.pages[get_url(harness, kind)] = ANSWERS["status 404"]
    assert harness.run() == 1
    with (tmp_path / "recorder.toml").open("a", encoding="utf-8") as config:
        config.write("[fetch]\noffline = true\n")
    harness.web.requests.clear()

    check(1)

    assert harness.web.requests == []


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", ["form name", "long number", "redirect to a path"])
def test_shows_no_marker_when_the_wrong_page_is_in_the_cache(
    harness: Harness, check: Callable[[int], str], kind: str, name: str
):
    url = get_url(harness, kind)
    harness.web.pages[f"https://www.sec.gov/{MARK}"] = harness.web.pages[url]
    harness.web.pages[url] = ANSWERS[name]
    with fetch.connect(load_config()) as client:
        client.get(url, source="edgar")

    check(1)


@pytest.mark.parametrize("kind", ["submissions", "10-K", "index", "exhibit"])
def test_shows_no_marker_when_a_page_holds_a_private_string(
    harness: Harness, check: Callable[[int], str], kind: str
):
    page = get_body(harness, kind)
    if kind == "submissions":
        page = json.dumps({**json.loads(page), "contact": EMAIL}).encode()
    else:
        page += EMAIL.encode()
    harness.web.pages[get_url(harness, kind)] = page

    check(1)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("Set-Cookie", f"{MARK}={MARK}; Domain=.sec.gov; Path=/{MARK}"),
        ("Content-Encoding", MARK),
        ("Content-Type", f"text/html; charset={MARK}"),
        ("Retry-After", MARK),
    ],
)
def test_shows_no_marker_when_a_header_of_each_correct_page_holds_it(
    harness: Harness, check: Callable[[int], str], name: str, value: str
):
    for url, page in list(harness.web.pages.items()):
        assert isinstance(page, bytes)
        harness.web.pages[url] = lambda _, page=page: httpx.Response(
            200, content=page, headers={name: value}
        )

    check(0)


USER, HOST = EMAIL.split("@")
ENCODED = {
    "entity": f"{USER}&#64;{HOST}".encode(),
    "percent": f"{USER}%40{HOST}".encode(),
    "tags": f"{USER}<b>@</b>{HOST}".encode(),
    "name": b"recorder&nbsp;TEST",
    "UTF-16": EMAIL.encode("utf-16"),
}


@pytest.mark.parametrize("kind", ["10-K", "10-Q", "8-K", "index", "exhibit"])
@pytest.mark.parametrize("name", ENCODED)
def test_writes_nothing_when_a_page_holds_an_encoded_private_string(
    harness: Harness, check: Callable[[int], str], kind: str, name: str
):
    page = get_body(harness, kind)
    changed = page.replace(b"</body>", ENCODED[name] + b"</body>")
    assert changed != page
    harness.web.pages[get_url(harness, kind)] = changed

    error = check(1)

    assert ("NUL byte" if name == "UTF-16" else "private string") in error
    assert list_files(harness.root) == []


@pytest.mark.parametrize("name", ["escaped value", "escaped key", "UTF-16"])
def test_writes_nothing_when_the_listing_holds_an_encoded_private_string(
    harness: Harness, check: Callable[[int], str], name: str
):
    listing = json.loads(get_body(harness, "submissions"))
    listing |= {EMAIL: 1} if name == "escaped key" else {"contact": EMAIL}
    text = json.dumps(listing)
    page = text.encode("utf-16") if name == "UTF-16" else text.replace("@", r"\u0040").encode()
    assert EMAIL.encode() not in page
    harness.web.pages[get_url(harness, "submissions")] = page

    error = check(1)

    assert ("NUL byte" if name == "UTF-16" else "private string") in error
    assert list_files(harness.root) == []


COLUMNS = ("form", "filingDate", "accessionNumber", "primaryDocument", "items")


def set_values(column: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(listing: dict[str, Any]) -> None:
        recent = listing["filings"]["recent"]
        recent[column] = [value] * len(recent[column])

    return change


LISTING_CHANGES: dict[str, Callable[[dict[str, Any]], object]] = {
    "cik": lambda page: page.update(cik=MARK),
    "filings": lambda page: page.update(filings=MARK),
    "recent": lambda page: page["filings"].update(recent=MARK),
    **{
        f"{name} as text": lambda page, name=name: page["filings"]["recent"].update({name: MARK})
        for name in COLUMNS
    },
    **{f"{name} with text": set_values(name, MARK) for name in COLUMNS},
    **{f"{name} with an object": set_values(name, {MARK: MARK}) for name in COLUMNS},
    "primaryDocument of another page": set_values("primaryDocument", f"{MARK}-other.htm"),
    "accessionNumber of another page": set_values("accessionNumber", f"{NUMBER}0000-73-{NUMBER}"),
}


@pytest.mark.parametrize("name", LISTING_CHANGES)
def test_shows_no_marker_when_a_listing_field_holds_it(
    harness: Harness, check: Callable[[int], str], name: str
):
    listing = json.loads(get_body(harness, "submissions"))
    LISTING_CHANGES[name](listing)
    harness.web.pages[get_url(harness, "submissions")] = json.dumps(listing).encode()

    check(1)


@pytest.mark.parametrize(
    ("kind", "old", "new"),
    [
        ("ticker list", '"MSFT"', f'"{MARK}"'),
        ("ticker list", NUMBER, f"{NUMBER}0000"),
        ("index", f">EX-99.{NUMBER}<", f">EX-99.{MARK}<"),
        ("index", f">EX-99.{NUMBER}<", f">EX-10.{NUMBER}<"),
        ("index", f"/{MARK}.htm", f"/{MARK}-other.htm"),
        ("index", f'/{MARK}.htm"', f'/{MARK}?{MARK}"'),
        ("index", ">8-K<", f">{MARK}<"),
        ("index", f"{NUMBER}0000", f"{NUMBER}1111"),
        ("10-K", "Form 10-K", f"Form 10-{MARK}"),
        ("10-K", "Microsoft", MARK),
        ("exhibit", "revenue", MARK),
    ],
)
def test_shows_no_marker_when_a_part_of_a_page_holds_it(
    harness: Harness, check: Callable[[int], str], kind: str, old: str, new: str
):
    page = get_body(harness, kind)
    assert old.encode() in page
    harness.web.pages[get_url(harness, kind)] = page.replace(old.encode(), new.encode())

    check(1)
