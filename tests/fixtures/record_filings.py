"""Record SEC filings of three companies as test fixtures. Run it by hand, with network:

    uv run python tests/fixtures/record_filings.py

It needs `edgar.user_agent` in the config that `THESISCHECK_CONFIG` names.
If `manifest.json` exists, it stops. Delete the folder `filings` to record a new set.
"""

import os
import sys

if __name__ == "__main__":
    # First, because an exception during the slow imports below must not print a path.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import tracebacks

    tracebacks.hide()

import gzip
import hashlib
import re
from collections.abc import Callable, Iterator
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

import httpx
from html_text import read_html
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
)
from recording import EMAIL, Leak, check_private, dump_json, list_private, read_config

from thesischeck import companies, edgar, fetch
from thesischeck.config import CONFIG_ENV, Config, ConfigError

FILINGS_DIR = Path(__file__).resolve().parent / "filings"
MANIFEST = "manifest.json"
COMPANIES = {"NVDA": "NVIDIA", "MSFT": "Microsoft", "INTC": "Intel"}
Form = Literal["10-K", "10-Q", "8-K"]
FORM_COUNTS: dict[Form, int] = {"10-K": 2, "10-Q": 1, "8-K": 1}
RESULTS_ITEM = "2.02"
LISTING_AGE = timedelta(days=1)
MAX_BYTES = 32 * 1024 * 1024
DELETE_CACHE = "delete the cache folder beside your config file and run again"

# The SEC formats in this file are not verified against the live site. `README.md` lists them.
FOLDER_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}"
# No pattern may scan past the next `<` and then fail, or broken HTML takes quadratic time.
INDEX_ROW = re.compile(r"<tr\b", re.IGNORECASE)
INDEX_ROW_END = re.compile(r"</tr\b", re.IGNORECASE)
INDEX_CELL = re.compile(r"<td\b[^<>]*>", re.IGNORECASE)
INDEX_CELL_END = re.compile(r"</td\b", re.IGNORECASE)
FILE_NAME = r"\w[\w.-]*"
ITEM = r"\s*\d{1,2}(\.\d{2})?\s*"
LINK_NAME = re.compile(rf'href="(?:[^"]*/)?({FILE_NAME})"', re.IGNORECASE)
EX_99 = re.compile(r"EX-99(\.\d+)?")
ERROR_TITLE = re.compile(
    r"SEC\.gov \||error|denied|exceeded|undeclared|unavailable|not found", re.IGNORECASE
)
FORM_NAME = re.compile(r"(?<![a-z])form\s*(\d+\s*-\s*[a-z]\w*(?:\s*/\s*a\b)?)", re.IGNORECASE)
INDEX_MARK = b"document format files"
KNOWN_FORMS = {name for form in FORM_COUNTS for name in (form, f"{form}/A")}


class Missing(LookupError):
    """SEC lists fewer filings or exhibits than the set needs."""


class WrongPage(ValueError):
    """The body is not the wanted page. The message holds no text of the page."""


class PageError(RuntimeError):
    """A page cannot be recorded.

    `label` names the page in words of this file. SEC chooses the URL, and it knows the user agent,
    so the message must not hold the URL.
    """

    def __init__(self, label: str, reason: str) -> None:
        super().__init__(f"{label}: {reason}")


def check_date(text: str) -> str:
    if date.fromisoformat(text).isoformat() != text:
        raise ValueError("the date is not YYYY-MM-DD")
    return text


class Filing(BaseModel):
    """One listing row. The strict types keep a changed SEC format out of the URLs."""

    model_config = ConfigDict(frozen=True)

    form: Form
    filed: Annotated[str, AfterValidator(check_date), Field(alias="filingDate")]
    accession: Annotated[str, Field(alias="accessionNumber", pattern=r"^\d{10}-\d{2}-\d{6}$")]
    document: Annotated[str, Field(alias="primaryDocument", pattern=f"^{FILE_NAME}$")]
    items: Annotated[str, Field(pattern=f"^({ITEM}(,{ITEM})*)?$")]

    @field_validator("items")
    @classmethod
    def check_items(cls, items: str, info: ValidationInfo) -> str:
        if info.data.get("form") == "8-K" and not items:
            raise ValueError("an 8-K has no items")
        return items

    @property
    def has_results(self) -> bool:
        return RESULTS_ITEM in map(str.strip, self.items.split(","))


LISTING_COLUMNS = [field.alias or name for name, field in Filing.model_fields.items()]


class Page(NamedTuple):
    """A page to record. `name` is its label without the ticker."""

    ticker: str
    name: str
    form: Form | None
    doc_type: str
    filed: str | None
    url: str
    body: bytes


def check_form(text: str, form: str) -> None:
    """Raise `WrongPage` if the first form that `text` names is not `form`.

    A cover page states its own form. A 10-Q names Form 10-K only further down.
    """
    match = FORM_NAME.search(text)
    found = "".join(match[1].split()).upper() if match else "no form"
    if found != form:
        shown = found if match is None or found in KNOWN_FORMS else "another form"
        raise WrongPage(f"the first form that the text names is not Form {form}. It names {shown}")


def check_document(body: bytes, ticker: str, doc_type: str) -> None:
    """Raise `WrongPage` if `body` is not a page of type `doc_type` from the company `ticker`.

    A 10-K, 10-Q or 8-K names its form first, and the company. An exhibit names the company,
    revenue and a dollar amount.
    """
    page = read_html(body.decode("utf-8", errors="replace"))
    if ERROR_TITLE.search(page.title):
        raise WrongPage("the title is that of an error page")
    if not page.is_html:
        raise WrongPage("the page is not HTML")
    if INDEX_MARK in body.lower():
        raise WrongPage("the page is the index page of a filing")
    name = COMPANIES[ticker]
    words = {name: rf"\b{name}\b"}
    if doc_type in FORM_COUNTS:
        check_form(page.text, doc_type)
    else:
        words |= {"revenue": r"\brevenues?\b", "a $ amount": r"\$\s*\d"}
    missing = [
        word for word, form in words.items() if not re.search(form, page.text, re.IGNORECASE)
    ]
    if missing:
        raise WrongPage(f"the text does not hold {', '.join(missing)}")


def read_tickers(body: bytes) -> dict[str, tuple[str, str]]:
    """Return the CIK and the name by ticker. Raise `WrongPage` if no row is usable."""
    try:
        return companies.parse_sec_rows(body, {})
    except ValueError:
        raise WrongPage("no row holds `ticker`, `cik_str` and `title`") from None


def check_index(body: bytes, accession: str) -> None:
    """Raise `WrongPage` if the index page does not name `accession`."""
    if accession.replace("-", "").encode() not in body:
        raise WrongPage("the index page does not name its accession")


def show_target(url: httpx.URL | None) -> str:
    """Return a fixed text for the target of a redirect.

    The server chooses the target and knows the user agent, so no part of the target is shown.
    """
    if url is None:
        return "an address that is not a valid http or https URL"
    if f".{url.host}".endswith(".sec.gov"):
        return "another page on sec.gov"
    return "another host"


def read_body[T](label: str, body: bytes, read: Callable[[bytes], T], next_step: str) -> T:
    """Return what `read` returns for `body`. Raise `PageError` if it raises `ValueError`."""
    try:
        return read(body)
    except WrongPage as error:
        reason = str(error)
    except ValueError:
        # Python and its libraries quote the body in their messages.
        reason = "the page cannot be read"
    raise PageError(label, f"{reason}. {next_step}")


def get_page[T](
    client: fetch.Client,
    label: str,
    url: str,
    read: Callable[[bytes], T],
    max_age: timedelta | None = None,
) -> tuple[bytes, T]:
    """Return the body of `url` and what `read` returns for it.

    Raise `PageError` with `label` if there is no answer from `url`, or if `read` raises
    `ValueError`. A fetched body that fails is not cached.
    """
    try:
        page = client.get(
            url,
            source="edgar",
            max_age=max_age,
            max_redirects=0,
            max_bytes=MAX_BYTES,
            validate=lambda body: read_body(label, body, read, "It is not cached."),
        )
    except fetch.Redirected as error:
        reason = f"the page redirects to {show_target(error.target)}."
        raise PageError(label, reason) from None
    except fetch.Refused as error:
        # The URL and the host are fixed or checked, so the reason is a status or an error type.
        raise PageError(label, f"{error.reason}.") from None
    except fetch.NotFound:
        raise PageError(label, "status 404.") from None
    except fetch.TooLarge as error:
        raise PageError(label, f"the page is larger than {error.limit} bytes.") from None
    except fetch.OfflineMiss:
        reason = "the page is not cached, and `fetch.offline` is true in the config."
        raise PageError(label, reason) from None
    # Another caller of the same cache may have followed a redirect.
    if httpx.URL(page.url) != httpx.URL(url):
        raise PageError(label, f"the cached answer is from another URL. To fix it, {DELETE_CACHE}.")
    # The client does not validate a cached body.
    next_step = f"It comes from the cache. To fetch it again, {DELETE_CACHE}."
    return page.content, read_body(label, page.content, read, next_step)


def read_submissions(listing: bytes, cik: str) -> list[Filing]:
    """Return the rows of the recorded forms in the submissions page of `cik`.

    Raise `WrongPage` that names the field if the page has another format or another CIK.
    """
    try:
        document = edgar.read_json(listing)
    except ValueError:
        raise WrongPage("the body is not a JSON object") from None
    if edgar.pad_cik(document.get("cik", "")) != edgar.pad_cik(cik):
        raise WrongPage("`cik` is not the CIK in the URL")
    filings = document.get("filings")
    recent = filings.get("recent") if isinstance(filings, dict) else None
    if not isinstance(recent, dict):
        raise WrongPage("`filings.recent` is not an object")
    columns: list[list[Any]] = []
    for name in LISTING_COLUMNS:
        column = recent.get(name)
        if not isinstance(column, list) or (columns and len(column) != len(columns[0])):
            raise WrongPage(f"`{name}` in `filings.recent` is not a list with one value per row")
        columns.append(column)
    rows: list[Filing] = []
    for values in zip(*columns, strict=True):
        row = dict(zip(LISTING_COLUMNS, values, strict=True))
        if isinstance(row["form"], str) and row["form"] not in FORM_COUNTS:
            continue
        try:
            rows.append(Filing.model_validate(row))
        except ValidationError as error:
            field = error.errors()[0]["loc"][0]
            raise WrongPage(f"`{field}` in `filings.recent` has another format") from None
    return rows


def pick_filings(label: str, rows: list[Filing]) -> list[tuple[int, Filing]]:
    """Return the newest original filings of each form, each with its number within the form.

    Raise `Missing` if a form has too few.
    """
    rows = sorted(rows, key=lambda row: row.filed, reverse=True)
    picked: list[tuple[int, Filing]] = []
    for form, count in FORM_COUNTS.items():
        found = [row for row in rows if row.form == form and (form != "8-K" or row.has_results)]
        if len(found) < count:
            kind = f"{form} with Item {RESULTS_ITEM}" if form == "8-K" else form
            raise Missing(f"{label}: the page lists {len(found)} of the {count} needed {kind}.")
        picked += enumerate(found[:count], start=1)
    return picked


def read_index(body: bytes, accession: str, document: str) -> list[tuple[str, str]]:
    """Return the type and the file name of each EX-99 exhibit in the index page of an 8-K.

    Raise `WrongPage` if the page does not name `accession`, or if no row has the type 8-K and
    a link to `document`. Raise it too if an exhibit has no link or a type unlike `EX_99`.
    """
    check_index(body, accession)
    exhibits: list[tuple[str, str]] = []
    has_primary = False
    for row in INDEX_ROW.split(body.decode("utf-8", errors="replace"))[1:]:
        columns = INDEX_CELL.split(INDEX_ROW_END.split(row, 1)[0])[1:]
        cells = [INDEX_CELL_END.split(column, 1)[0] for column in columns]
        if len(cells) < 4:
            continue
        doc_type = cells[3].strip()
        # Only the name is used, so a link cannot send the user agent to another host.
        link = LINK_NAME.search(cells[2])
        if doc_type == "8-K" and link is not None and link[1] == document:
            has_primary = True
        if "EX-99" not in doc_type.upper():
            continue
        if not EX_99.fullmatch(doc_type):
            raise WrongPage("the type cell of an EX-99 row does not match EX_99")
        if link is None:
            raise WrongPage("an EX-99 row has no link to a file in its third cell")
        exhibits.append((doc_type, link[1]))
    if not has_primary:
        raise WrongPage(
            "no row has the Type 8-K in its fourth cell "
            "and a link to `primaryDocument` in its third cell"
        )
    return exhibits


def fetch_pages(client: fetch.Client, ticker: str, cik: str) -> Iterator[Page]:
    """Yield the submissions page of `ticker`, then the pages of each picked filing."""
    name = "submissions"
    label = f"{ticker} {name}"
    url = edgar.SUBMISSIONS_URL.format(cik=cik)
    listing, rows = get_page(client, label, url, partial(read_submissions, cik=cik), LISTING_AGE)
    yield Page(ticker, name, None, "submissions", None, url, listing)
    for number, filing in pick_filings(label, rows):
        form, filed, accession = filing.form, filing.filed, filing.accession
        folder = FOLDER_URL.format(cik=int(cik), folder=accession.replace("-", ""))
        filing_name = f"{form} {number}"
        url = f"{folder}/{filing.document}"
        read = partial(check_document, ticker=ticker, doc_type=form)
        body, _ = get_page(client, f"{ticker} {filing_name}", url, read)
        yield Page(ticker, filing_name, form, form, filed, url, body)
        if form != "8-K":
            continue
        name = f"{filing_name} index"
        label = f"{ticker} {name}"
        url = f"{folder}/{accession}-index.htm"
        index, exhibits = get_page(
            client, label, url, partial(read_index, accession=accession, document=filing.document)
        )
        yield Page(ticker, name, form, "index", filed, url, index)
        if not exhibits:
            raise Missing(
                f"{label}: the page lists no EX-99 exhibit. "
                f"If the live page lists one, {DELETE_CACHE}."
            )
        for position, (doc_type, file_name) in enumerate(exhibits, start=1):
            name = f"{filing_name} exhibit {position}"
            url = f"{folder}/{file_name}"
            read = partial(check_document, ticker=ticker, doc_type=doc_type)
            body, _ = get_page(client, f"{ticker} {name}", url, read)
            yield Page(ticker, name, form, doc_type, filed, url, body)


def fetch_set(client: fetch.Client) -> dict[str, Page]:
    """Return each page to record by its path in `FILINGS_DIR`."""
    _, ciks = get_page(
        client, "SEC ticker list", companies.SEC_TICKERS_URL, read_tickers, LISTING_AGE
    )
    pages: dict[str, Page] = {}
    for ticker in COMPANIES:
        if ticker not in ciks:
            raise companies.UnknownTicker(ticker)
        for seq, page in enumerate(fetch_pages(client, ticker, ciks[ticker][0]), start=1):
            # `doc_type` and the file name at SEC are untrusted text, so no path holds them.
            pages[f"{ticker}/{seq:02d}-{page.name.replace(' ', '-')}.gz"] = page
    return dict(sorted(pages.items()))


def write_set(pages: dict[str, Page], private: dict[str, str]) -> None:
    """Write the pages, then the manifest. Raise `Leak` before the first write."""
    manifest = dump_json(
        [
            {
                "ticker": page.ticker,
                "form": page.form,
                "doc_type": page.doc_type,
                "path": path,
                "url": page.url,
                "sha256": hashlib.sha256(page.body).hexdigest(),
                "filed": page.filed,
            }
            for path, page in pages.items()
        ]
    )
    check_private(MANIFEST, manifest, private)
    for path, page in pages.items():
        check_private(path, page.body, private)
    total = 0
    for path, page in pages.items():
        data = gzip.compress(page.body, mtime=0)
        target = FILINGS_DIR / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        total += len(data)
        print(f"{path}  {len(data)} bytes")
    # Written last, so a failed run leaves no set that looks complete.
    (FILINGS_DIR / MANIFEST).write_bytes(manifest)
    print(f"{len(pages)} files, {total} bytes")


def check_agent(cfg: Config) -> None:
    """Raise `ConfigError` if SEC cannot use `edgar.user_agent`. The message holds no value."""
    agent = (cfg.edgar.user_agent or "").strip()
    if not agent:
        raise ConfigError(
            "edgar.user_agent is not set in the config file. "
            "Set it to a name and an email, "
            f"in a config file outside the repo that {CONFIG_ENV} names."
        )
    if not (agent.isascii() and agent.isprintable()):
        raise ConfigError("edgar.user_agent holds a character that is not printable ASCII.")
    if not EMAIL.search(agent):
        raise ConfigError("edgar.user_agent holds no email address. Add one after the name.")


def main() -> int:
    if (FILINGS_DIR / MANIFEST).exists():
        print(
            f"{FILINGS_DIR.name}/{MANIFEST} exists. Delete the folder to record a new set.",
            file=sys.stderr,
        )
        return 1
    try:
        cfg = read_config()
        check_agent(cfg)
        with fetch.connect(cfg) as client:
            pages = fetch_set(client)
        write_set(pages, list_private(cfg, None))
    except (ConfigError, Leak, Missing, PageError, companies.UnknownTicker) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped before the set was complete. Run it again.", file=sys.stderr)
        return 1
    except OSError as error:
        # The text of an `OSError` holds the full path.
        print(
            f"Cannot read or write the config, the cache or {FILINGS_DIR.name}: "
            f"{type(error).__name__}.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
