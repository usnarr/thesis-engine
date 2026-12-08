import csv
import datetime as dt
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import duckdb
from pydantic import BaseModel

from thesischeck.fetch import Client

DDL = """
CREATE TABLE IF NOT EXISTS companies (
    ticker VARCHAR PRIMARY KEY,
    cik VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    aliases JSON NOT NULL,
    sic VARCHAR,
    sector VARCHAR,
    fiscal_year_end VARCHAR,
    in_universe BOOLEAN NOT NULL
);
CREATE TABLE IF NOT EXISTS loads (
    source VARCHAR NOT NULL,
    "key" VARCHAR NOT NULL,
    loaded_at TIMESTAMP NOT NULL,
    rows_total INTEGER NOT NULL,
    dropped JSON NOT NULL,
    PRIMARY KEY (source, "key")
);
CREATE TABLE IF NOT EXISTS sectors (
    sector VARCHAR PRIMARY KEY,
    etf VARCHAR NOT NULL
);
"""

CoverageStatus = Literal["ok", "fallback", "missing", "not_applicable"]
LoadSource = Literal["facts", "prices", "macro", "companies"]


class NotLoaded(LookupError):
    """The store holds no data for `source` and `key`. The message names the load to run."""

    def __init__(self, source: str, key: str) -> None:
        super().__init__(f"no {source} data for {key}: run the {source} load first")
        self.source = source
        self.key = key


class UnknownMetric(LookupError):
    """The metric name is not in the tag map."""

    def __init__(self, name: str) -> None:
        super().__init__(f"unknown metric: {name}")
        self.name = name


class UnknownTicker(LookupError):
    """The ticker is not in the stored SEC company list."""

    def __init__(self, ticker: str) -> None:
        super().__init__(f"unknown ticker: {ticker}")
        self.ticker = ticker


class LoadResult(BaseModel):
    source: LoadSource
    key: str
    skipped: bool
    rows_added: int
    rows_total: int
    dropped: dict[str, int]
    latest_known_at: dt.date | None = None
    warnings: list[str] = []


class Coverage(BaseModel):
    ticker: str
    metric: str
    periods_found: int
    first_period_end: dt.date | None = None
    last_period_end: dt.date | None = None
    tag_used: str | None = None
    rank_used: int | None = None
    status: CoverageStatus


class Company(BaseModel):
    ticker: str
    cik: str
    name: str
    aliases: list[str] = []
    sic: str | None = None
    sector: str | None = None
    sector_etf: str | None = None
    fiscal_year_end: str | None = None
    in_universe: bool = True


SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
UNIVERSE_PATH = Path(__file__).with_name("universe.csv")
LEGAL_SUFFIXES = frozenset(
    {"inc", "corp", "corporation", "co", "ltd", "plc", "holdings", "company"}
)
COLUMNS = "ticker, cik, name, aliases, sic, sector, fiscal_year_end, in_universe"


def normalize_name(name: str) -> str:
    """Return `name` in lower case, without punctuation and without trailing legal suffixes."""
    text = re.sub(r"[^a-z0-9\s]", "", name.lower())
    words = text.split()
    while len(words) > 1 and words[-1] in LEGAL_SUFFIXES:
        words.pop()
    return " ".join(words)


def read_sector_etfs(con: duckdb.DuckDBPyConnection) -> dict[str, str]:
    return dict(con.execute("SELECT sector, etf FROM sectors").fetchall())


def read_universe() -> dict[str, str]:
    with UNIVERSE_PATH.open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle)
        return {row["ticker"].strip().upper(): row["sector"].strip() for row in rows}


def count_companies(con: duckdb.DuckDBPyConnection) -> int:
    row = con.execute("SELECT count(*) FROM companies").fetchone()
    return int(row[0]) if row else 0


def read_load(con: duckdb.DuckDBPyConnection) -> tuple[datetime, int] | None:
    row = con.execute(
        "SELECT loaded_at, rows_total FROM loads WHERE source = 'companies' AND \"key\" = 'sec'"
    ).fetchone()
    return (row[0], int(row[1])) if row else None


def parse_sec_rows(content: bytes, dropped: dict[str, int]) -> dict[str, tuple[str, str]]:
    """Return ticker -> (cik, name). Count unusable rows in `dropped`."""
    data = json.loads(content)
    entries = data.values() if isinstance(data, dict) else data
    found: dict[str, tuple[str, str]] = {}
    for entry in entries:
        try:
            ticker = str(entry["ticker"]).strip().upper()
            cik = f"{int(entry['cik_str']):010d}"
            name = str(entry["title"]).strip()
        except (KeyError, TypeError, ValueError):
            dropped["bad_row"] = dropped.get("bad_row", 0) + 1
            continue
        if not ticker or not name:
            dropped["bad_row"] = dropped.get("bad_row", 0) + 1
        elif ticker in found:
            dropped["duplicate_ticker"] = dropped.get("duplicate_ticker", 0) + 1
        else:
            found[ticker] = (cik, name)
    return found


def load_companies(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    *,
    max_age: timedelta | None = None,
) -> LoadResult:
    """Load the universe file and the SEC company list into `companies`.

    Store `client.cfg.sectors.etf` with the rows, so reads give the same ETF for the same store.
    Skip the load when the stored rows are younger than `max_age`.
    """
    now = datetime.now(UTC).replace(tzinfo=None)
    previous = read_load(con)
    if max_age is not None and previous is not None and now - previous[0] < max_age:
        return LoadResult(
            source="companies",
            key="sec",
            skipped=True,
            rows_added=0,
            rows_total=previous[1],
            dropped={},
        )

    dropped: dict[str, int] = {}
    content = client.get(SEC_TICKERS_URL, source="edgar", max_age=max_age).content
    sec = parse_sec_rows(content, dropped)
    universe = read_universe()
    missing = sum(1 for ticker in universe if ticker not in sec)
    if missing:
        dropped["universe_not_in_sec"] = missing

    before = count_companies(con)
    rows = [
        (ticker, cik, name, universe.get(ticker), ticker in universe)
        for ticker, (cik, name) in sec.items()
    ]
    con.execute("UPDATE companies SET in_universe = false, sector = NULL")
    if rows:
        con.executemany(
            """
            INSERT INTO companies (ticker, cik, name, aliases, sector, in_universe)
            VALUES (?, ?, ?, '[]', ?, ?)
            ON CONFLICT (ticker) DO UPDATE SET
                cik = excluded.cik,
                name = excluded.name,
                sector = excluded.sector,
                in_universe = excluded.in_universe
            """,
            rows,
        )
    con.execute("DELETE FROM sectors")
    if client.cfg.sectors.etf:
        con.executemany(
            "INSERT INTO sectors (sector, etf) VALUES (?, ?)",
            list(client.cfg.sectors.etf.items()),
        )
    total = count_companies(con)
    con.execute(
        """
        INSERT INTO loads (source, "key", loaded_at, rows_total, dropped)
        VALUES ('companies', 'sec', ?, ?, ?)
        ON CONFLICT (source, "key") DO UPDATE SET
            loaded_at = excluded.loaded_at,
            rows_total = excluded.rows_total,
            dropped = excluded.dropped
        """,
        [now, total, json.dumps(dropped)],
    )
    return LoadResult(
        source="companies",
        key="sec",
        skipped=False,
        rows_added=total - before,
        rows_total=total,
        dropped=dropped,
    )


def build_company(row: tuple[Any, ...], etfs: dict[str, str]) -> Company:
    ticker, cik, name, aliases, sic, sector, fiscal_year_end, in_universe = row
    return Company(
        ticker=ticker,
        cik=cik,
        name=name,
        aliases=json.loads(aliases) if isinstance(aliases, str) else list(aliases),
        sic=sic,
        sector=sector,
        sector_etf=etfs.get(sector) if sector else None,
        fiscal_year_end=fiscal_year_end,
        in_universe=bool(in_universe),
    )


def get_company(con: duckdb.DuckDBPyConnection, ticker: str) -> Company:
    """Return the company for `ticker`. Raise `UnknownTicker` or `NotLoaded`."""
    row = con.execute(
        f"SELECT {COLUMNS} FROM companies WHERE ticker = ?", [ticker.strip().upper()]
    ).fetchone()
    if row is None:
        if count_companies(con) == 0:
            raise NotLoaded("companies", "sec")
        raise UnknownTicker(ticker)
    return build_company(row, read_sector_etfs(con))


def find_company(con: duckdb.DuckDBPyConnection, name: str) -> Company | None:
    """Return the company whose name or alias matches `name`, or None.

    A match on more than one CIK gives None. One CIK with several tickers gives the first ticker.
    """
    target = normalize_name(name)
    if not target:
        return None
    matches: list[tuple[Any, ...]] = []
    for row in con.execute(f"SELECT {COLUMNS} FROM companies ORDER BY ticker").fetchall():
        aliases = json.loads(row[3]) if isinstance(row[3], str) else list(row[3])
        if target in {normalize_name(text) for text in [row[2], *aliases]}:
            matches.append(row)
    if len({row[1] for row in matches}) != 1:
        return None
    return build_company(matches[0], read_sector_etfs(con))


def get_universe(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Return the tickers with `in_universe` set, ordered by ticker. Raise `NotLoaded`."""
    if count_companies(con) == 0:
        raise NotLoaded("companies", "sec")
    rows = con.execute("SELECT ticker FROM companies WHERE in_universe ORDER BY ticker").fetchall()
    return [row[0] for row in rows]


__all__ = [
    "DDL",
    "Company",
    "Coverage",
    "CoverageStatus",
    "LoadResult",
    "LoadSource",
    "NotLoaded",
    "UnknownMetric",
    "UnknownTicker",
    "find_company",
    "get_company",
    "get_universe",
    "load_companies",
]
