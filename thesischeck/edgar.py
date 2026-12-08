from collections.abc import Iterator, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb

from thesischeck.fetch import Client


def get(client: Client, url: str, *, max_age: timedelta | None = None) -> bytes:
    """Return the body of `url`, sent with `cfg.edgar.user_agent` and the SEC rate limit.

    Raise `ConfigError` if the user agent is not set.
    """
    raise NotImplementedError


def get_cik(con: duckdb.DuckDBPyConnection, client: Client, ticker: str) -> str:
    """Return the 10-digit CIK for `ticker`. Raise `UnknownTicker` if the SEC list has none."""
    raise NotImplementedError


def get_company_facts(
    client: Client, cik: str, *, max_age: timedelta = timedelta(days=1)
) -> dict[str, Any]:
    """Return the parsed company-facts document for `cik`."""
    raise NotImplementedError


def get_submissions(
    client: Client, cik: str, *, max_age: timedelta = timedelta(days=1)
) -> dict[str, Any]:
    """Return the parsed submissions document for `cik`."""
    raise NotImplementedError


def read_bulk(path: Path, ciks: Sequence[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Return an iterator of `(cik, company-facts document)` for each CIK in the bulk archive."""
    raise NotImplementedError
