from pathlib import Path

import pytest
from filing_site import (
    CIKS,
    Entry,
    Harness,
    list_files,
    make_body,
    make_index,
    make_listing,
    read_manifest,
)
from fixtures.record_filings import check_document, check_index, read_submissions
from test_recorded_filings import FILINGS_DIR, SOURCES, find_entry, read_body, rewrite
from web import Web

NEXT_STEP = (
    "If the page is not the filing, delete `filings` and the cache folder, then record again. "
    "If it is the correct filing, the rule of this check is wrong. "
    "Report the file and do not record it again."
)
FORMS = ["10-K", "10-Q", "8-K"]
BUSY = b"<html><body>Service is busy. Reference 18.2d35</body></html>"


def check_content(entry: Entry, body: bytes) -> None:
    """Raise `ValueError` if `body` is not the page that `entry` names."""
    if entry.doc_type == "submissions":
        read_submissions(body, CIKS[entry.ticker])
    elif entry.doc_type == "index":
        check_index(body, entry.url.rpartition("/")[2].removesuffix("-index.htm"))
    else:
        check_document(body, entry.ticker, entry.doc_type)


def find_content_problems(root: Path) -> list[str]:
    problems = []
    for entry in read_manifest(root):
        try:
            check_content(entry, read_body(root, entry))
        except ValueError as error:
            problems.append(f"{entry.path}: {error}. {NEXT_STEP}")
    return problems


@pytest.fixture
def harness(tmp_path: Path, web: Web, monkeypatch: pytest.MonkeyPatch) -> Harness:
    return Harness(tmp_path, web, monkeypatch)


@pytest.fixture(params=SOURCES)
def root(request: pytest.FixtureRequest) -> Path:
    if request.param == "recorded":
        return FILINGS_DIR
    harness = request.getfixturevalue("harness")
    assert harness.run() == 0
    return harness.root


def test_holds_the_named_page_when_reading_each_file(root: Path):
    assert find_content_problems(root) == []


def get_url(harness: Harness, doc_type: str) -> str:
    if doc_type == "EX-99":
        return f"{harness.site.get_wanted('INTC', '8-K')[0].folder}/release.htm"
    return harness.site.get_wanted("INTC", doc_type)[0].url


def make_wrong_page(harness: Harness, doc_type: str, kind: str) -> tuple[bytes, str]:
    """Return a page with digits that is not the INTC page of `doc_type`, and the reason."""
    page = make_body(get_url(harness, doc_type))
    named = f"Form {doc_type}".encode()
    other = b"FORM 10-Q" if doc_type == "10-K" else b"FORM 10-K"
    not_first = f"the first form that the text names is not Form {doc_type}. It names "
    if kind == "busy page":
        lacks = "the text does not hold Intel, revenue, a $ amount"
        return BUSY, lacks if doc_type == "EX-99" else f"{not_first}no form."
    if kind == "index page":
        [release] = harness.site.get_wanted("INTC", "8-K")
        index = make_index(release, harness.site.exhibits["INTC"])
        return index, "the page is the index page of a filing"
    if kind == "other company":
        return page.replace(b"Intel", b"Other"), "the text does not hold Intel"
    changed, found = {
        "other form that names this one": (
            other + b" for the year. See our " + named,
            other.decode().removeprefix("FORM "),
        ),
        "amendment": (named + b"/A", f"{doc_type}/A"),
        "amendment with spaces": (named + b" / A", f"{doc_type}/A"),
        "form with a longer name": (named + b"405. See " + named, "another form"),
    }[kind]
    assert named in page
    return page.replace(named, changed), f"{not_first}{found}."


WRONG_PAGES = [
    *(
        (t, kind)
        for t in [*FORMS, "EX-99"]
        for kind in ("busy page", "index page", "other company")
    ),
    *(
        (form, kind)
        for form in FORMS
        for kind in (
            "other form that names this one",
            "amendment",
            "amendment with spaces",
            "form with a longer name",
        )
    ),
]


@pytest.mark.parametrize(("doc_type", "kind"), WRONG_PAGES)
def test_recorder_writes_and_caches_nothing_when_a_page_with_digits_is_wrong(
    harness: Harness, capsys: pytest.CaptureFixture[str], doc_type: str, kind: str
):
    url = get_url(harness, doc_type)
    page = harness.web.pages[url]
    harness.web.pages[url], reason = make_wrong_page(harness, doc_type, kind)

    assert harness.run() == 1

    [line] = capsys.readouterr().err.splitlines()
    label = "INTC 8-K 1 exhibit 1" if doc_type == "EX-99" else f"INTC {doc_type} 1"
    assert line.startswith(f"{label}: {reason}")
    assert "://" not in line
    assert url.rpartition("/")[2] not in line
    assert list_files(harness.root) == []
    harness.web.pages[url] = page
    assert harness.run() == 0


@pytest.mark.parametrize(("doc_type", "kind"), WRONG_PAGES)
def test_check_names_file_when_a_wrong_page_is_stored(harness: Harness, doc_type: str, kind: str):
    assert harness.run() == 0
    entry = find_entry(harness.root, doc_type)
    body, reason = make_wrong_page(harness, doc_type, kind)
    rewrite(harness.root, entry, body)

    [problem] = find_content_problems(harness.root)

    assert problem.startswith(f"{entry.path}: {reason}")


def make_entry(doc_type: str, url: str = "https://www.sec.gov/x.htm") -> Entry:
    form = doc_type if doc_type in FORMS else "8-K"
    row = {"ticker": "INTC", "form": form, "doc_type": doc_type, "path": "x.gz", "url": url}
    return Entry.model_validate({**row, "sha256": "", "filed": "2025-11-24"})


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize(
    "cover",
    [
        "FORM {}",
        "Form&nbsp;{}",
        "<b>Form</b> <span>{}</span>",
        "<p>Form</p><p>{}</p>",
        "F<small>ORM</small> {}",
    ],
)
@pytest.mark.parametrize(
    "hyphen",
    ["-", " - ", "</b><b>-", "-</b><b>", "&#8208;", "&#8209;", "&#8210;", "&#8211;", "\u2010"],
)
def test_accepts_document_when_its_text_names_the_form_first(form: str, cover: str, hyphen: str):
    name = cover.format(form.replace("-", hyphen))
    text = f"{name}<p>I<small>NTEL</small> CORPORATION</p><p>See Form 10-Q and Form 10-K.</p>"

    check_content(make_entry(form), f"<html><body>{text}</body></html>".encode())


@pytest.mark.parametrize(
    ("name", "found"),
    [
        ("8-k / a", "8-K/A"),
        ("10-q", "10-Q"),
        ("10-Q" + "x" * 50, "another form"),
        ("10-q\u00e9_7", "another form"),
        ("10-Recorder Test", "another form"),
        ("20-F", "another form"),
    ],
)
def test_names_found_form_only_when_the_recorder_knows_it(name: str, found: str):
    body = f"<html><body>Form {name} Intel</body></html>".encode()

    with pytest.raises(ValueError, match=rf"It names {found}$"):
        check_content(make_entry("10-K"), body)


@pytest.mark.parametrize(
    "before",
    [
        "<ix:header><ix:hidden><ix:nonNumeric>Form 8-K</ix:nonNumeric></ix:hidden></ix:header>",
        "<IX:HEADER>Form 8-K</IX:HEADER>",
        "Platform 8-K",
        "</body><head>Form 8-K<title>Form 8-K</title>Form 8-K</head><body>",
    ],
    ids=["XBRL header", "XBRL header in upper case", "longer word", "head"],
)
def test_ignores_form_when_it_is_hidden_or_part_of_a_word(before: str):
    body = f"<html><body>{before}<p>FORM 10-K</p>Intel</body></html>".encode()

    check_content(make_entry("10-K"), body)


@pytest.mark.parametrize("doc_type", [*FORMS, "EX-99"])
def test_refuses_page_when_only_its_html_tag_is_missing(harness: Harness, doc_type: str):
    page = make_body(get_url(harness, doc_type))
    check_content(make_entry(doc_type), page)

    with pytest.raises(ValueError, match="the page is not HTML"):
        check_content(make_entry(doc_type), page.replace(b"<html>", b""))


@pytest.mark.parametrize("amount", ["$13.7", "$ 13.7", "<td>$</td><td>13.7</td>"])
@pytest.mark.parametrize("word", ["revenue", "revenues", "Revenues"])
def test_accepts_exhibit_when_it_states_revenue_in_dollars(word: str, amount: str):
    body = f"<html><body>Intel {word} were {amount} billion</body></html>".encode()

    check_content(make_entry("EX-99.1"), body)


def test_accepts_document_when_its_tags_are_upper_case():
    body = b"<HTML><HEAD><TITLE>x</TITLE></HEAD><BODY>FORM 10-K Intel</BODY></HTML>"

    check_content(make_entry("10-K"), body)


@pytest.mark.parametrize(
    ("text", "missing"),
    [
        ("Microsoft revenue was $1 billion", "Intel"),
        ("Intelligent revenue was $1 billion", "Intel"),
        ("Intel sales were $1 billion", "revenue"),
        ("Intel revenue rose 5 percent", r"a \$ amount"),
    ],
)
def test_refuses_exhibit_when_text_lacks_a_word_of_a_results_release(text: str, missing: str):
    with pytest.raises(ValueError, match=f"does not hold {missing}$"):
        check_content(make_entry("EX-99.1"), f"<html><body>{text}</body></html>".encode())


def test_accepts_listing_pages_and_exhibit_when_they_are_the_named_pages(harness: Harness):
    [release] = harness.site.get_wanted("INTC", "8-K")
    index = make_index(release, harness.site.exhibits["INTC"])
    listing = make_listing("INTC", harness.site.history["INTC"])
    exhibit = b"<html><body>INTEL: revenue was $1.2 billion</body></html>"

    check_content(make_entry("index", release.index_url), index)
    check_content(make_entry("submissions"), listing)
    check_content(make_entry("EX-99.1"), exhibit)


@pytest.mark.parametrize("doc_type", ["index", "submissions"])
def test_refuses_listing_page_when_it_is_of_another_filing(harness: Harness, doc_type: str):
    [release] = harness.site.get_wanted("INTC", "8-K")
    [other] = harness.site.get_wanted("MSFT", "8-K")
    body = {
        "index": make_index(other, harness.site.exhibits["MSFT"]),
        "submissions": make_listing("MSFT", harness.site.history["MSFT"]),
    }[doc_type]

    with pytest.raises(ValueError):
        check_content(make_entry(doc_type, release.index_url), body)
