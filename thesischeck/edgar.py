import json
import zipfile
from collections.abc import Iterator, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb

from thesischeck.companies import UnknownTicker, load_companies
from thesischeck.fetch import Client

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"


def pad_cik(cik: str | int) -> str:
    return str(cik).strip().zfill(10)


def get(client: Client, url: str, *, max_age: timedelta | None = None) -> bytes:
    """Return the body of `url`, sent with `cfg.edgar.user_agent` and the SEC rate limit.

    Raise `ConfigError` if the user agent is not set.
    """
    return client.get(url, source="edgar", max_age=max_age).content


def get_cik(con: duckdb.DuckDBPyConnection, client: Client, ticker: str) -> str:
    """Return the 10-digit CIK for `ticker`.

    On a miss, run `companies.load_companies` unless it ran in the last day.
    Raise `UnknownTicker` if the SEC list has no such ticker.
    """
    symbol = ticker.strip().upper()
    query = "SELECT cik FROM companies WHERE ticker = ?"
    row = con.execute(query, [symbol]).fetchone()
    if row is None:
        load_companies(con, client, max_age=timedelta(days=1))
        row = con.execute(query, [symbol]).fetchone()
    if row is None:
        raise UnknownTicker(ticker)
    return str(row[0])


def get_company_facts(
    client: Client, cik: str, *, max_age: timedelta = timedelta(days=1)
) -> dict[str, Any]:
    """Return the parsed company-facts document for `cik`."""
    return json.loads(get(client, FACTS_URL.format(cik=pad_cik(cik)), max_age=max_age))


def get_submissions(
    client: Client, cik: str, *, max_age: timedelta = timedelta(days=1)
) -> dict[str, Any]:
    """Return the parsed submissions document for `cik`."""
    return json.loads(get(client, SUBMISSIONS_URL.format(cik=pad_cik(cik)), max_age=max_age))


def read_bulk(path: Path, ciks: Sequence[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Return an iterator of `(cik, company-facts document)` for each CIK in the bulk archive.

    A CIK that has no member in the archive yields nothing.
    """
    with zipfile.ZipFile(path) as archive:
        members = set(archive.namelist())
        for cik in ciks:
            padded = pad_cik(cik)
            name = f"CIK{padded}.json"
            if name in members:
                yield padded, json.loads(archive.read(name))
