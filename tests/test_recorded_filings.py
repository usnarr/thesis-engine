import gzip
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from filing_site import (
    CIKS,
    EMAIL,
    MANIFEST,
    Entry,
    Harness,
    list_files,
    read_manifest,
)
from test_leaks import CONTENT_PATTERNS
from web import Web, get_submissions_url

from thesischeck.config import Config

FILINGS_DIR = Path(__file__).resolve().parent / "fixtures" / "filings"
NOT_RECORDED = "no filings are recorded. Run tests/fixtures/record_filings.py."
# The skip looks at the folder, not at the manifest. A set without its manifest must fail.
SOURCES = [
    "hand-made",
    pytest.param(
        "recorded", marks=pytest.mark.skipif(not FILINGS_DIR.exists(), reason=NOT_RECORDED)
    ),
]
FORM_COUNTS = {"10-K": 2, "10-Q": 1, "8-K": 1}
EX_99 = re.compile(r"EX-99(\.\d+)?")
EX_99_CELL = re.compile(r">\s*(EX-99(?:\.\d+)?)\s*<")
OTHER_ADDRESS = re.compile(r"[\w.+-]+@(?!sec\.gov\b)[\w-]+\.\w+", re.IGNORECASE)
HOME_PATH = CONTENT_PATTERNS["home path"]
# Split here, because `test_leaks.py` scans this file for the same pattern.
SAMPLE_HOME = "/home" + "/someone/"


@pytest.fixture
def recorded_set(tmp_path: Path, web: Web, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a folder that the recorder filled from the hand-made site."""
    harness = Harness(tmp_path, web, monkeypatch)
    assert harness.run() == 0
    return harness.root


@pytest.fixture(params=SOURCES)
def root(request: pytest.FixtureRequest) -> Path:
    if request.param == "recorded":
        return FILINGS_DIR
    return request.getfixturevalue("recorded_set")


def read_body(root: Path, entry: Entry) -> bytes:
    return gzip.decompress((root / entry.path).read_bytes())


def find_file_problems(root: Path) -> list[str]:
    """Compare the files on disk with the manifest: names, gzip format and sha256."""
    entries = read_manifest(root)
    paths = [entry.path for entry in entries]
    problems = [
        f"not in the manifest: {n}" for n in list_files(root) if n not in [*paths, MANIFEST]
    ]
    problems += [f"listed twice: {path}" for path in sorted(set(paths)) if paths.count(path) > 1]
    for entry in entries:
        if not (root / entry.path).is_file():
            problems.append(f"no file: {entry.path}")
            continue
        try:
            body = read_body(root, entry)
        except (OSError, EOFError):
            problems.append(f"not gzip: {entry.path}")
            continue
        if hashlib.sha256(body).hexdigest() != entry.sha256:
            problems.append(f"wrong sha256: {entry.path}")
    return problems


def list_newest(listing: bytes, cik: str) -> list[tuple[str, str, str]]:
    """Return `(form, filing date, URL)` of the wanted filings in a submissions page."""
    recent = json.loads(listing)["filings"]["recent"]
    columns = ("form", "filingDate", "accessionNumber", "primaryDocument", "items")
    rows = sorted(
        zip(*(recent[name] for name in columns), strict=True), key=lambda row: row[1], reverse=True
    )
    found = []
    for form, count in FORM_COUNTS.items():
        matches = [
            (form, filed, f"https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{name}")
            for row_form, filed, accession, name, items in rows
            if row_form == form and (form != "8-K" or "2.02" in map(str.strip, items.split(",")))
            for folder in [accession.replace("-", "")]
        ]
        found += matches[:count]
    return found


def find_set_problems(root: Path) -> list[str]:
    """Compare the manifest with the filings that its own listing pages name."""
    entries = read_manifest(root)
    problems = []
    for ticker, cik in CIKS.items():
        rows = [entry for entry in entries if entry.ticker == ticker]
        listings = [e for e in rows if e.doc_type == "submissions"]
        indexes = [e for e in rows if e.doc_type == "index"]
        exhibits = [e for e in rows if EX_99.fullmatch(e.doc_type)]
        primary = [e for e in rows if e.doc_type == e.form]
        if len(rows) != len(listings) + len(indexes) + len(exhibits) + len(primary):
            problems.append(f"{ticker}: an entry has an unknown doc_type")
        for form, count in FORM_COUNTS.items():
            if sum(e.form == form for e in primary) != count:
                problems.append(f"{ticker}: the count of {form} is not {count}")
        if [e.url for e in listings] != [get_submissions_url(cik)] or len(indexes) != 1:
            problems.append(f"{ticker}: the listing pages are not one submissions and one index")
            continue
        newest = list_newest(read_body(root, listings[0]), cik)
        if sorted((str(e.form), str(e.filed), e.url) for e in primary) != sorted(newest):
            problems.append(f"{ticker}: the filings are not the newest in the submissions page")
        release = [e for e in primary if e.form == "8-K"]
        folders = {e.url.rpartition("/")[0] for e in [*release, *indexes, *exhibits]}
        dates = {(e.form, e.filed) for e in [*release, *indexes, *exhibits]}
        if len(folders) != 1 or len(dates) != 1:
            problems.append(f"{ticker}: the 8-K, its index and its exhibits do not match")
        index = read_body(root, indexes[0]).decode("utf-8", errors="replace")
        if not exhibits or {e.doc_type for e in exhibits} != set(EX_99_CELL.findall(index)):
            problems.append(f"{ticker}: the EX-99 exhibits are not those of the index page")
    return problems


def find_text_problems(root: Path) -> list[str]:
    """Search the manifest and each decompressed file for a home path or a private address.

    A press release prints the addresses of its press contacts, and the file is stored unchanged.
    So the address check covers the manifest and the listing pages, not the filing documents.
    """
    manifest = (root / MANIFEST).read_text(encoding="utf-8")
    texts = [(MANIFEST, manifest, True)]
    for entry in read_manifest(root):
        body = read_body(root, entry).decode("utf-8", errors="replace")
        texts.append((entry.path, body, entry.doc_type in ("submissions", "index")))
    problems = [f"home path: {name}" for name, text, _ in texts if HOME_PATH.search(text)]
    problems += [
        f"address: {name}"
        for name, text, listing in texts
        if listing and OTHER_ADDRESS.search(text)
    ]
    return problems


def test_matches_manifest_when_reading_each_file(root: Path):
    assert find_file_problems(root) == []


def test_holds_the_newest_filings_of_each_ticker_when_comparing_with_listing_pages(root: Path):
    assert find_set_problems(root) == []


def test_holds_no_home_path_or_private_address_when_reading_decompressed_text(root: Path):
    assert find_text_problems(root) == []


def test_serves_each_url_with_its_sha256_when_files_back_the_mock_transport(
    root: Path, web: Web, cfg: Config
):
    entries = read_manifest(root)
    web.pages = {entry.url: read_body(root, entry) for entry in entries}
    client = web.connect(cfg)

    served = {
        entry.url: hashlib.sha256(client.get(entry.url, source="edgar").content).hexdigest()
        for entry in entries
    }

    assert len(served) == len(entries) >= 21
    assert served == {entry.url: entry.sha256 for entry in entries}


def find_entry(root: Path, doc_type: str) -> Entry:
    return next(e for e in read_manifest(root) if e.ticker == "INTC" and e.doc_type == doc_type)


def rewrite(root: Path, entry: Entry, body: bytes) -> None:
    """Store `body` with a correct sha256, so that only the check under test can object."""
    (root / entry.path).write_bytes(gzip.compress(body, mtime=0))
    text = (root / MANIFEST).read_text(encoding="utf-8")
    digest = hashlib.sha256(body).hexdigest()
    (root / MANIFEST).write_text(text.replace(entry.sha256, digest), encoding="utf-8")


def change_body(root: Path) -> None:
    entry = find_entry(root, "10-Q")
    (root / entry.path).write_bytes(gzip.compress(read_body(root, entry) + b" ", mtime=0))


def store_plain(root: Path) -> None:
    entry = find_entry(root, "10-Q")
    (root / entry.path).write_bytes(read_body(root, entry))


def delete_file(root: Path) -> None:
    (root / find_entry(root, "10-Q").path).unlink()


def add_file(root: Path) -> None:
    (root / "extra.htm.gz").write_bytes(gzip.compress(b"extra", mtime=0))


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (change_body, "wrong sha256"),
        (store_plain, "not gzip"),
        (delete_file, "no file"),
        (add_file, "not in the manifest"),
    ],
)
def test_reports_file_when_it_does_not_match_manifest(
    recorded_set: Path, damage: Callable[[Path], None], problem: str
):
    damage(recorded_set)

    [found] = find_file_problems(recorded_set)
    assert found.startswith(problem)


@pytest.mark.parametrize("doc_type", ["10-K", "10-Q", "8-K", "EX-99", "index", "submissions"])
def test_reports_ticker_when_manifest_lacks_an_entry(recorded_set: Path, doc_type: str):
    dropped = find_entry(recorded_set, doc_type)
    rows = [e.model_dump(mode="json") for e in read_manifest(recorded_set) if e != dropped]
    (recorded_set / MANIFEST).write_text(json.dumps(rows), encoding="utf-8")

    problems = find_set_problems(recorded_set)

    assert problems
    assert all(problem.startswith("INTC: ") for problem in problems)


@pytest.mark.parametrize(
    ("doc_type", "text", "problem"),
    [
        ("10-K", SAMPLE_HOME, "home path"),
        ("submissions", SAMPLE_HOME, "home path"),
        ("submissions", EMAIL, "address"),
        ("index", EMAIL, "address"),
    ],
)
def test_reports_file_when_decompressed_text_holds_private_string(
    recorded_set: Path, doc_type: str, text: str, problem: str
):
    entry = find_entry(recorded_set, doc_type)
    rewrite(recorded_set, entry, read_body(recorded_set, entry) + text.encode())

    assert find_text_problems(recorded_set) == [f"{problem}: {entry.path}"]
