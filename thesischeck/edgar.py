import zipfile
from collections.abc import Iterator, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb

from thesischeck.companies import UnknownTicker, clean_ticker, load_companies
from thesischeck.fetch import BadBody, Client, parse_json

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"


def pad_cik(cik: str | int) -> str:
    return str(cik).strip().zfill(10)


def read_json(body: bytes) -> dict[str, Any]:
    """Return the JSON object in `body`. Raise `ValueError` if it is not a JSON object."""
    data = parse_json(body)
    if not isinstance(data, dict):
        raise ValueError("the body is not a JSON object")
    return data


def get(client: Client, url: str, *, max_age: timedelta | None = None) -> bytes:
    """Return the body of `url`, sent with `cfg.edgar.user_agent` and the SEC rate limit.

    On a cache miss, raise `ConfigError` if the user agent is not set.
    """
    return client.get(url, source="edgar", max_age=max_age).content


def get_json(client: Client, url: str, *, max_age: timedelta | None) -> dict[str, Any]:
    """Return the JSON object at `url`.

    Raise `BadBody` if a fetched body is not one. A bad body is never cached.
    """
    body = client.get(url, source="edgar", max_age=max_age, validate=read_json).content
    return read_json(body)


def get_cik(con: duckdb.DuckDBPyConnection, client: Client, ticker: str) -> str:
    """Return the 10-digit CIK for `ticker`.

    On a miss, run `companies.load_companies` unless it ran in the last day.
    Raise `UnknownTicker` if the SEC list has no such ticker.
    """
    symbol = clean_ticker(ticker)
    query = "SELECT cik FROM companies WHERE ticker = ?"
    row = con.execute(query, [symbol]).fetchone()
    if row is None:
        load_companies(con, client, max_age=timedelta(days=1))
        row = con.execute(query, [symbol]).fetchone()
    if row is None:
        raise UnknownTicker(symbol)
    return str(row[0])


def get_company_facts(
    client: Client, cik: str, *, max_age: timedelta | None = timedelta(days=1)
) -> dict[str, Any]:
    """Return the parsed company-facts document for `cik`."""
    return get_json(client, FACTS_URL.format(cik=pad_cik(cik)), max_age=max_age)


def get_submissions(
    client: Client, cik: str, *, max_age: timedelta | None = timedelta(days=1)
) -> dict[str, Any]:
    """Return the parsed submissions document for `cik`."""
    return get_json(client, SUBMISSIONS_URL.format(cik=pad_cik(cik)), max_age=max_age)


def read_member(archive: zipfile.ZipFile, cik: str) -> dict[str, Any] | None:
    """Return the company-facts document of `cik` from an open bulk archive, or None.

    Raise `BadBody` if the member is not a JSON object.
    """
    name = f"CIK{pad_cik(cik)}.json"
    try:
        body = archive.read(name)
    except KeyError:
        return None
    try:
        return read_json(body)
    except ValueError:
        raise BadBody(f"{archive.filename}!{name}", "Download the bulk archive again.") from None


def read_bulk(path: Path, ciks: Sequence[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Return an iterator of `(cik, company-facts document)` for each CIK in the bulk archive.

    A CIK that has no member in the archive yields nothing.
    Raise `BadBody` for a member that is not a JSON object.
    """
    with zipfile.ZipFile(path) as archive:
        for cik in ciks:
            document = read_member(archive, cik)
            if document is not None:
                yield pad_cik(cik), document
