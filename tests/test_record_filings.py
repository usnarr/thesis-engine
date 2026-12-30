import contextlib
import hashlib
import itertools
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from filing_site import (
    AGENT,
    CIKS,
    EMAIL,
    MANIFEST,
    RATE_PER_S,
    SCRIPT,
    Harness,
    list_files,
    read_manifest,
    write_config,
)
from web import Web, get_submissions_url

from thesischeck import companies

ROOT = Path(__file__).resolve().parents[1]
USER = "zq-recorder-user"
NEWEST_FIRST, OLDEST_FIRST = "newest first", "oldest first"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give the process a made-up user name and home folder."""
    folder = tmp_path / "zq-recorder-home"
    for name in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        monkeypatch.setenv(name, USER)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(folder))
    return folder


@pytest.fixture
def harness(tmp_path: Path, web: Web, home: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    return Harness(tmp_path, web, monkeypatch)


class TestSelection:
    @pytest.mark.parametrize("order", [NEWEST_FIRST, OLDEST_FIRST])
    def test_records_newest_original_filings_when_listing_holds_amendments_and_older_ones(
        self, harness: Harness, order: str
    ):
        if order == OLDEST_FIRST:
            for filings in harness.site.history.values():
                filings.reverse()
            harness.site.publish()

        assert harness.run() == 0

        found = [
            (e.ticker, e.form, str(e.filed), e.url)
            for e in read_manifest(harness.root)
            if e.doc_type == e.form
        ]
        wanted = [
            (f.ticker, f.form, f.filed, f.url)
            for ticker in CIKS
            for form in ("10-K", "10-Q", "8-K")
            for f in harness.site.get_wanted(ticker, form)
        ]
        assert len(wanted) == 12
        assert sorted(found) == sorted(wanted)

    def test_records_each_ex_99_exhibit_when_8k_lists_other_documents(self, harness: Harness):
        assert harness.run() == 0

        found = [
            (e.ticker, e.form, e.doc_type, str(e.filed), e.url)
            for e in read_manifest(harness.root)
            if e.doc_type.startswith("EX-")
        ]
        folders = {t: harness.site.get_wanted(t, "8-K")[0].folder for t in CIKS}
        assert sorted(found) == [
            ("INTC", "8-K", "EX-99", "2025-11-24", f"{folders['INTC']}/release.htm"),
            ("MSFT", "8-K", "EX-99.1", "2025-11-24", f"{folders['MSFT']}/release.htm"),
            ("NVDA", "8-K", "EX-99.1", "2025-11-24", f"{folders['NVDA']}/release.htm"),
            ("NVDA", "8-K", "EX-99.2", "2025-11-24", f"{folders['NVDA']}/commentary.htm"),
        ]

    def test_records_listing_pages_when_run_succeeds(self, harness: Harness):
        assert harness.run() == 0

        found = [
            (e.ticker, e.form, e.doc_type, e.filed and str(e.filed), e.url)
            for e in read_manifest(harness.root)
            if e.doc_type != e.form and not e.doc_type.startswith("EX-")
        ]
        wanted = []
        for ticker, cik in CIKS.items():
            [release] = harness.site.get_wanted(ticker, "8-K")
            wanted.append((ticker, None, "submissions", None, get_submissions_url(cik)))
            wanted.append((ticker, "8-K", "index", release.filed, release.index_url))
        assert sorted(found, key=str) == sorted(wanted, key=str)


class TestFiles:
    def test_stores_unchanged_bodies_with_their_sha256_when_run_succeeds(self, harness: Harness):
        assert harness.run() == 0

        entries = read_manifest(harness.root)
        bodies = harness.read_bodies()
        assert list_files(harness.root) == sorted([MANIFEST, *(e.path for e in entries)])
        assert all(e.path.endswith(".gz") for e in entries)
        for entry in entries:
            assert bodies[entry.path] == harness.web.pages[entry.url], entry.url
            assert entry.sha256 == hashlib.sha256(bodies[entry.path]).hexdigest(), entry.url

    def test_writes_no_time_and_no_name_when_compressing(self, harness: Harness):
        assert harness.run() == 0

        entries = read_manifest(harness.root)
        assert entries
        for entry in entries:
            header = (harness.root / entry.path).read_bytes()[:8]
            assert header == b"\x1f\x8b\x08\x00\x00\x00\x00\x00", entry.path

    def test_writes_equal_files_when_recording_again_into_an_empty_folder(self, harness: Harness):
        assert harness.run() == 0
        first = {name: (harness.root / name).read_bytes() for name in list_files(harness.root)}
        harness.root = harness.root.with_name("again")

        assert harness.run() == 0

        assert {n: (harness.root / n).read_bytes() for n in list_files(harness.root)} == first

    def test_sorts_manifest_by_path_when_run_succeeds(self, harness: Harness):
        assert harness.run() == 0

        paths = [e.path for e in read_manifest(harness.root)]
        assert len(paths) == 22
        assert paths == sorted(set(paths))

    def test_prints_each_path_and_total_size_when_run_succeeds(
        self, harness: Harness, capsys: pytest.CaptureFixture[str]
    ):
        assert harness.run() == 0

        out = capsys.readouterr().out
        paths = [e.path for e in read_manifest(harness.root)]
        total = sum((harness.root / path).stat().st_size for path in paths)
        assert [path for path in paths if path not in out] == []
        assert str(total) in out.replace(",", "")


class TestRequests:
    def test_sends_configured_agent_to_sec_hosts_when_recording(self, harness: Harness):
        assert harness.run() == 0

        requests = harness.web.requests
        assert {r.headers["User-Agent"] for r in requests} == {AGENT}
        assert {r.url.host for r in requests} <= {"www.sec.gov", "data.sec.gov"}

    def test_spaces_requests_at_configured_rate_when_recording(self, harness: Harness):
        assert harness.run() == 0

        gaps = [later - earlier for earlier, later in itertools.pairwise(harness.starts)]
        assert len(gaps) >= 21
        assert min(gaps) >= 1 / RATE_PER_S - 1e-9

    def test_requests_only_recorded_pages_and_ticker_list_when_recording(self, harness: Harness):
        assert harness.run() == 0

        urls = Counter(harness.web.list_urls())
        urls.pop(companies.SEC_TICKERS_URL, None)
        assert urls == Counter(e.url for e in read_manifest(harness.root))

    def test_sends_no_request_and_keeps_files_when_manifest_exists(
        self, harness: Harness, capsys: pytest.CaptureFixture[str]
    ):
        assert harness.run() == 0
        before = {name: (harness.root / name).read_bytes() for name in list_files(harness.root)}
        harness.web.requests.clear()
        harness.web.pass_days(30)
        capsys.readouterr()

        assert harness.run() == 1

        assert harness.web.requests == []
        assert MANIFEST in capsys.readouterr().err
        assert {n: (harness.root / n).read_bytes() for n in list_files(harness.root)} == before


class TestMissing:
    @pytest.mark.parametrize("ticker", CIKS)
    @pytest.mark.parametrize("form", ["10-K", "10-Q", "8-K"])
    def test_exits_one_naming_ticker_and_form_when_listing_has_too_few(
        self, harness: Harness, capsys: pytest.CaptureFixture[str], ticker: str, form: str
    ):
        harness.site.drop(ticker, form)
        harness.site.publish()

        assert harness.run() == 1

        error = capsys.readouterr().err
        assert ticker in error
        assert form in error
        assert not (harness.root / MANIFEST).exists()

    @pytest.mark.parametrize("ticker", CIKS)
    def test_exits_one_naming_ticker_and_exhibit_when_8k_has_no_ex_99(
        self, harness: Harness, capsys: pytest.CaptureFixture[str], ticker: str
    ):
        harness.site.exhibits[ticker] = []
        harness.site.publish()

        assert harness.run() == 1

        error = capsys.readouterr().err
        assert ticker in error
        assert "EX-99" in error
        assert not (harness.root / MANIFEST).exists()


class TestRetry:
    def test_requests_only_the_missing_pages_when_run_again_after_a_failure(self, harness: Harness):
        broken = harness.site.get_wanted("INTC", "10-Q")[0].url
        page = harness.web.pages.pop(broken)
        assert harness.run() == 1
        assert not (harness.root / MANIFEST).exists()
        harness.web.pages[broken] = page

        assert harness.run() == 0

        urls = Counter(harness.web.list_urls())
        assert {url: n for url, n in urls.items() if n > 1} == {broken: 2}
        entries = read_manifest(harness.root)
        assert list_files(harness.root) == sorted([MANIFEST, *(e.path for e in entries)])

    @pytest.mark.parametrize("body", [b"<html>busy</html>", b"[]"])
    def test_fetches_listing_again_when_its_first_body_was_not_an_object(
        self, harness: Harness, body: bytes
    ):
        url = get_submissions_url(CIKS["MSFT"])
        page = harness.web.pages[url]
        harness.web.pages[url] = body
        assert harness.run() == 1
        assert not (harness.root / MANIFEST).exists()
        harness.web.pages[url] = page

        assert harness.run() == 0


def list_private(home: Path) -> dict[str, str]:
    return {
        "agent": AGENT,
        "email": EMAIL,
        "user": USER,
        "home": str(home),
        "home with slashes": home.as_posix(),
        "repo": str(ROOT),
    }


def get_page_url(harness: Harness, place: str) -> str:
    [release] = harness.site.get_wanted("MSFT", "8-K")
    return {
        "10-K": harness.site.get_wanted("MSFT", "10-K")[1].url,
        "10-Q": harness.site.get_wanted("MSFT", "10-Q")[0].url,
        "8-K": release.url,
        "exhibit": f"{release.folder}/release.htm",
        "index": release.index_url,
        "submissions": get_submissions_url(CIKS["MSFT"]),
    }[place]


def check_leak_refused(harness: Harness, capsys: pytest.CaptureFixture[str], secret: str) -> None:
    assert harness.run() == 1

    captured = capsys.readouterr()
    assert captured.err.strip()
    assert secret.lower() not in (captured.out + captured.err).lower()
    assert not (harness.root / MANIFEST).exists()
    holders = [n for n, body in harness.read_bodies().items() if secret.encode() in body]
    assert holders == []


class TestOrder:
    def test_writes_no_manifest_when_a_filing_file_cannot_be_written(self, harness: Harness):
        assert harness.run() == 0
        path = read_manifest(harness.root)[-1].path
        harness.root = harness.root.with_name("blocked")
        # A folder in the place of the file makes its write fail on each system.
        (harness.root / path).mkdir(parents=True)

        with contextlib.suppress(OSError):
            harness.run()

        assert not (harness.root / MANIFEST).exists()


class TestLeaks:
    @pytest.mark.parametrize(
        "kind", ["agent", "email", "user", "home", "home with slashes", "repo"]
    )
    def test_refuses_file_without_printing_string_when_body_holds_private_string(
        self, harness: Harness, home: Path, capsys: pytest.CaptureFixture[str], kind: str
    ):
        secret = list_private(home)[kind]
        url = get_page_url(harness, "10-K")
        harness.web.pages[url] = f"<html><body>{secret}</body></html>".encode()

        check_leak_refused(harness, capsys, secret)

    @pytest.mark.parametrize("place", ["10-Q", "8-K", "exhibit", "index", "submissions"])
    def test_refuses_file_when_any_recorded_page_holds_email(
        self, harness: Harness, capsys: pytest.CaptureFixture[str], place: str
    ):
        url = get_page_url(harness, place)
        page = harness.web.pages[url]
        assert isinstance(page, bytes)
        if place == "submissions":
            page = json.dumps({**json.loads(page), "contact": EMAIL}).encode()
        else:
            page = page.replace(b"</body>", f"<p>{EMAIL}</p></body>".encode())
        harness.web.pages[url] = page

        check_leak_refused(harness, capsys, EMAIL)

    @pytest.mark.parametrize("agent", [f"Recorder Test ({EMAIL})", f"Recorder Test <{EMAIL}>"])
    def test_refuses_file_when_agent_wraps_the_email_in_brackets(
        self, harness: Harness, capsys: pytest.CaptureFixture[str], agent: str
    ):
        harness.write_config(agent)
        url = get_page_url(harness, "exhibit")
        harness.web.pages[url] = f"<html><body>{EMAIL}</body></html>".encode()

        check_leak_refused(harness, capsys, EMAIL)

    def test_writes_no_manifest_when_only_a_url_holds_user_name(
        self, harness: Harness, capsys: pytest.CaptureFixture[str]
    ):
        filing = harness.site.get_wanted("MSFT", "10-K")[0]
        listing_url = get_submissions_url(CIKS["MSFT"])
        listing = harness.web.pages[listing_url]
        assert isinstance(listing, bytes)
        # The JSON escape hides the name from a scan of the raw listing, but not from its parser.
        hidden = f"\\u{ord(USER[0]):04x}{USER[1:]}.htm"
        harness.web.pages[listing_url] = listing.replace(
            json.dumps(filing.document).encode(), f'"{hidden}"'.encode()
        )
        harness.web.pages[f"{filing.folder}/{USER}.htm"] = harness.web.pages[filing.url]

        check_leak_refused(harness, capsys, USER)

    def test_holds_no_private_string_when_run_succeeds(self, harness: Harness, home: Path):
        assert harness.run() == 0

        texts = [body.decode("latin-1") for body in harness.read_bodies().values()]
        texts.append((harness.root / MANIFEST).read_text(encoding="utf-8"))
        texts += list_files(harness.root)
        assert [k for k, s in list_private(home).items() if any(s in t for t in texts)] == []


class TestConfig:
    @pytest.mark.parametrize("agent", [None, "", "   "])
    def test_exits_one_naming_key_without_request_when_agent_is_not_set(
        self, harness: Harness, capsys: pytest.CaptureFixture[str], agent: str | None
    ):
        harness.write_config(agent)

        assert harness.run() == 1

        assert "edgar.user_agent" in capsys.readouterr().err
        assert harness.web.requests == []
        assert not (harness.root / MANIFEST).exists()

    def test_exits_one_without_traceback_when_started_as_script_without_agent(self, tmp_path: Path):
        config = tmp_path / "recorder.toml"
        write_config(config, None)
        # A dead proxy keeps the child process off the network, where `no_network` cannot reach.
        proxy = "http://127.0.0.1:9"
        env = {**os.environ, "THESISCHECK_CONFIG": str(config), "HTTPS_PROXY": proxy}

        done = subprocess.run(
            [sys.executable, str(SCRIPT)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

        assert done.returncode == 1
        assert done.stderr.strip()
        assert "Traceback" not in done.stderr
