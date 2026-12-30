import contextlib
import datetime as dt
import hashlib
import json
import math
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, computed_field

from thesischeck import companies, edgar, periods, store
from thesischeck.companies import Company as Company
from thesischeck.companies import Coverage as Coverage
from thesischeck.companies import LoadResult as LoadResult
from thesischeck.companies import NotLoaded as NotLoaded
from thesischeck.companies import UnknownMetric as UnknownMetric
from thesischeck.companies import UnknownTicker as UnknownTicker
from thesischeck.companies import find_company as find_company
from thesischeck.companies import get_company as get_company
from thesischeck.companies import get_universe as get_universe
from thesischeck.companies import load_companies as load_companies
from thesischeck.fetch import Client

if TYPE_CHECKING:
    from thesischeck.tagmap import MetricEntry

FiscalPeriod = Literal["Q1", "Q2", "Q3", "Q4", "H1", "M9", "FY"]
Unit = Literal["USD", "shares", "USD/shares"]
Freq = Literal["quarter", "annual", "ttm"]
Statement = Literal["income", "cash_flow", "balance", "other"]
Kind = Literal["flow", "stock", "per_share", "average", "cover"]
PeriodKind = Literal["Q", "FY", "TTM", "point"]

DDL = """
CREATE TABLE IF NOT EXISTS facts (
    fact_id VARCHAR PRIMARY KEY,
    cik VARCHAR NOT NULL,
    metric VARCHAR NOT NULL,
    tag VARCHAR NOT NULL,
    entry_rank INTEGER NOT NULL,
    "value" DOUBLE NOT NULL,
    unit VARCHAR NOT NULL,
    period_start DATE,
    period_end DATE NOT NULL,
    fiscal_year INTEGER,
    fiscal_period VARCHAR,
    form VARCHAR NOT NULL,
    known_at DATE NOT NULL,
    accession VARCHAR NOT NULL
);
"""


class Fact(BaseModel):
    fact_id: str
    ticker: str
    metric: str
    value: float  # As filed. tagmap.resolve applies the sign of the tag entry.
    unit: Unit
    period_start: dt.date | None
    period_end: dt.date
    fiscal_year: int | None
    fiscal_period: FiscalPeriod | None
    form: str
    known_at: dt.date
    accession: str
    tag: str

    @computed_field
    @property
    def fiscal_label(self) -> str | None:
        if self.fiscal_year is None or self.fiscal_period is None:
            return None
        if self.fiscal_period == "FY":
            return f"FY{self.fiscal_year}"
        return f"FY{self.fiscal_year}{self.fiscal_period}"


class Value(BaseModel):
    ticker: str
    metric: str
    value: float | None
    unit: Unit
    period: PeriodKind
    period_start: dt.date | None = None
    period_end: dt.date
    fiscal_year: int | None = None
    fiscal_period: FiscalPeriod | None = None
    fiscal_label: str | None = None
    known_at: dt.date | None = None
    formula_id: str
    ids: list[str] = []
    warnings: list[str] = []


class MetricDef(BaseModel):
    name: str
    label: str
    statement: Statement
    kind: Kind
    unit: Unit


class Period(BaseModel):
    fiscal_year: int
    fiscal_period: FiscalPeriod
    period_end: dt.date
    label: str


class Line(BaseModel):
    metric: str
    label: str
    unit: Unit
    cells: list[Value]


class Statements(BaseModel):
    ticker: str
    freq: Freq
    as_of: dt.date | None = None
    periods: list[Period]
    income: list[Line]
    cash_flow: list[Line]
    balance: list[Line]
    other: list[Line]


FACT_COLUMNS = [
    "fact_id",
    "cik",
    "metric",
    "tag",
    "entry_rank",
    "value",
    "unit",
    "period_start",
    "period_end",
    "fiscal_year",
    "fiscal_period",
    "form",
    "known_at",
    "accession",
]


@dataclass(frozen=True, slots=True)
class Quarter:
    fiscal_year: int
    index: int
    start: dt.date
    end: dt.date

    @property
    def label(self) -> str:
        return f"FY{self.fiscal_year}Q{self.index}"


@dataclass(frozen=True, slots=True)
class Year:
    """A closed fiscal year of the quarter grid."""

    fiscal_year: int
    start: dt.date
    end: dt.date


@dataclass(frozen=True, slots=True)
class View:
    """The visible facts of one ticker at one `as_of`, with the quarter grid they span."""

    ticker: str
    facts: list[Fact]
    quarters: list[Quarter]
    years: list[Year]
    by_id: dict[str, Fact]
    accession_ends: dict[str, dt.date]
    splits: list[dt.date]
    entries: "dict[str, MetricEntry]"


def load(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    tickers: Sequence[str],
    *,
    bulk: Path | None = None,
    max_age: timedelta | None = None,
) -> list[LoadResult]:
    """Fetch the filings for `tickers` and store the mapped facts, one result per ticker.

    Read the company-facts documents from the `bulk` archive when it is set.
    Skip a ticker whose stored facts are younger than `max_age`.
    A ticker that fails with a `companies.ITEM_ERRORS` error gets the warning `error:<reason>`
    and adds no rows. The load goes on with the next ticker.
    Raise `zipfile.BadZipFile` or `OSError` if the bulk archive cannot be opened.
    """
    from thesischeck import tagmap

    entries = tagmap.load_map()
    forms = client.cfg.edgar.forms
    results: list[LoadResult] = []
    with contextlib.ExitStack() as stack:
        archive = None if bulk is None else stack.enter_context(zipfile.ZipFile(bulk))
        for ticker in map(companies.clean_ticker, tickers):
            try:
                result = load_ticker(
                    con, client, ticker, entries, forms, archive=archive, max_age=max_age
                )
            except companies.ITEM_ERRORS as error:
                result = make_failed(con, ticker, error)
            results.append(result)
    return results


def make_failed(con: duckdb.DuckDBPyConnection, ticker: str, error: Exception) -> LoadResult:
    try:
        total, latest = count_facts(con, companies.get_company(con, ticker).cik)
    except (UnknownTicker, NotLoaded):
        total, latest = 0, None
    return LoadResult(
        source="facts",
        key=ticker,
        skipped=False,
        rows_added=0,
        rows_total=total,
        dropped={},
        latest_known_at=latest,
        warnings=[companies.name_error(error)],
    )


def list_metrics() -> list[MetricDef]:
    """Return the definition of every mapped metric."""
    from thesischeck import tagmap

    return tagmap.list_defs()


def get_facts(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    metrics: Sequence[str] | None = None,
    *,
    as_of: dt.date | None = None,
    start: dt.date | None = None,
    end: dt.date | None = None,
    vintages: bool = False,
) -> list[Fact]:
    """Return the stored facts, ordered by period end.

    Return only facts with `known_at <= as_of` when `as_of` is set.
    With `vintages`, return every vintage of every tag. Else return one fact per metric and
    period: the tag with the best tag-map rank, then its newest vintage.
    Raise `UnknownTicker`, `UnknownMetric` or `NotLoaded`.
    """
    from thesischeck import tagmap

    entries = tagmap.load_map()
    names = None if metrics is None else {e.name for e in select_entries(entries, metrics)}
    rows = read_facts(con, companies.get_company(con, ticker), as_of)
    chosen = [
        fact
        for fact in rows
        if (names is None or fact.metric in names)
        and (start is None or fact.period_end >= start)
        and (end is None or fact.period_end <= end)
    ]
    return sorted(chosen if vintages else pick_best(chosen, entries), key=order_fact)


def get_fact(con: duckdb.DuckDBPyConnection, fact_id: str) -> Fact | None:
    """Return the fact stored under `fact_id`, or None."""
    rows = store.fetch_dicts(
        con,
        "SELECT f.*, (SELECT min(c.ticker) FROM companies c WHERE c.cik = f.cik) AS ticker "
        "FROM facts f WHERE f.fact_id = ?",
        [fact_id],
    )
    if not rows:
        return None
    row = rows[0]
    return Fact.model_validate({**row, "ticker": row["ticker"] or row["cik"]})


def as_of(facts: list[Fact], day: dt.date) -> list[Fact]:
    """Return the facts with `known_at <= day`, one per metric and period, like `get_facts`."""
    from thesischeck import tagmap

    return pick_best([fact for fact in facts if fact.known_at <= day], tagmap.load_map())


def get_quarters(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    metrics: Sequence[str] | None = None,
    *,
    as_of: dt.date | None = None,
    n: int | None = None,
) -> dict[str, list[Value]]:
    """Return the quarterly values per metric, oldest first, limited to the last `n`.

    Raise `UnknownTicker`, `UnknownMetric` or `NotLoaded`.
    """
    from thesischeck import tagmap

    entries = tagmap.load_map()
    chosen = list(entries.values()) if metrics is None else select_entries(entries, metrics)
    view = read_view(con, companies.get_company(con, ticker), as_of, entries)
    return {
        entry.name: take_last(make_quarters(view, entry, resolve_metric(view, entry)), n)
        for entry in chosen
    }


def get_series(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    metric: str,
    *,
    freq: Freq = "quarter",
    as_of: dt.date | None = None,
    n: int | None = None,
) -> list[Value]:
    """Return the values of one metric at `freq`, oldest first, limited to the last `n`.

    Raise `UnknownTicker`, `UnknownMetric` or `NotLoaded`.
    """
    from thesischeck import tagmap

    entries = tagmap.load_map()
    [entry] = select_entries(entries, [metric])
    view = read_view(con, companies.get_company(con, ticker), as_of, entries)
    return take_last(make_series(view, entry, freq), n)


def ttm(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    metric: str,
    *,
    as_of: dt.date | None = None,
) -> Value:
    """Return the trailing twelve months of a flow or per-share metric, else the latest quarter.

    Raise `UnknownTicker`, `UnknownMetric` or `NotLoaded`.
    """
    from thesischeck import tagmap

    entries = tagmap.load_map()
    [entry] = select_entries(entries, [metric])
    view = read_view(con, companies.get_company(con, ticker), as_of, entries)
    quarters = make_quarters(view, entry, resolve_metric(view, entry))
    if not quarters:
        raise NotLoaded("facts", view.ticker, as_of)
    return sum_quarters(view, quarters[-4:], entry.kind)


def get_statements(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    *,
    freq: Freq = "quarter",
    as_of: dt.date | None = None,
    n: int = 5,
) -> Statements:
    """Return the four statement groups as lines aligned on the last `n` periods, newest first.

    Raise `UnknownTicker` or `NotLoaded`.
    """
    from thesischeck import tagmap

    entries = tagmap.load_map()
    view = read_view(con, companies.get_company(con, ticker), as_of, entries)
    lines: dict[Statement, list[Line]] = {"income": [], "cash_flow": [], "balance": [], "other": []}
    for entry in entries.values():
        cells = take_last(make_series(view, entry, freq), n)
        lines[entry.statement].append(
            Line(metric=entry.name, label=entry.label, unit=entry.unit, cells=cells[::-1])
        )
    return Statements(
        ticker=view.ticker,
        freq=freq,
        as_of=as_of,
        periods=take_last(make_periods(view, freq), n)[::-1],
        income=lines["income"],
        cash_flow=lines["cash_flow"],
        balance=lines["balance"],
        other=lines["other"],
    )


def get_coverage(
    con: duckdb.DuckDBPyConnection, tickers: Sequence[str] | None = None
) -> list[Coverage]:
    """Return one `Coverage` per ticker and metric. Cover the universe when `tickers` is None."""
    from thesischeck import tagmap

    entries = tagmap.load_map()
    names = (
        companies.get_universe(con)
        if tickers is None
        else [companies.clean_ticker(t) for t in tickers]
    )
    result: list[Coverage] = []
    for ticker in names:
        company = companies.get_company(con, ticker)
        try:
            view = read_view(con, company, None, entries)
        except NotLoaded:
            view = None
        result += [cover_metric(view, company, entry) for entry in entries.values()]
    return result


def load_ticker(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    ticker: str,
    entries: "dict[str, MetricEntry]",
    forms: Sequence[str],
    *,
    archive: zipfile.ZipFile | None,
    max_age: timedelta | None,
) -> LoadResult:
    if max_age is not None and is_fresh(con, client, ticker, max_age):
        total, latest = count_facts(con, companies.get_company(con, ticker).cik)
        return LoadResult(
            source="facts",
            key=ticker,
            skipped=True,
            rows_added=0,
            rows_total=total,
            dropped={},
            latest_known_at=latest,
        )
    cache_age = timedelta(days=1) if max_age is None else max_age
    # Fetch before the transaction. get_cik can run load_companies, which opens its own
    # transaction, and DuckDB does not nest transactions.
    cik = edgar.get_cik(con, client, ticker)
    submissions = edgar.get_submissions(client, cik, max_age=cache_age)
    document = read_document(client, cik, archive, cache_age)
    rows, malformed = read_rows(document)
    before, _ = count_facts(con, cik)
    warnings: list[str] = []
    if (document.get("facts") or {}).get("us-gaap"):
        records, dropped = build_records(cik, rows, entries, forms)
    else:
        records, dropped = [], Counter[str]()
        warnings.append("unsupported:no_us_gaap")
    if malformed:
        dropped["malformed"] += malformed
    with store.transaction(con):
        update_company(con, cik, submissions)
        insert_facts(con, records)
        total, latest = count_facts(con, cik)
        write_load(con, client, ticker, total, dict(dropped))
    return LoadResult(
        source="facts",
        key=ticker,
        skipped=False,
        rows_added=total - before,
        rows_total=total,
        dropped=dict(sorted(dropped.items())),
        latest_known_at=latest,
        warnings=warnings,
    )


def is_fresh(
    con: duckdb.DuckDBPyConnection, client: Client, ticker: str, max_age: timedelta
) -> bool:
    row = con.execute(
        "SELECT loaded_at FROM loads WHERE source = 'facts' AND \"key\" = ?", [ticker]
    ).fetchone()
    return row is not None and client.now() - row[0] < max_age


def count_facts(con: duckdb.DuckDBPyConnection, cik: str) -> tuple[int, dt.date | None]:
    row = con.execute("SELECT count(*), max(known_at) FROM facts WHERE cik = ?", [cik]).fetchone()
    return (row[0], row[1]) if row else (0, None)


def write_load(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    ticker: str,
    total: int,
    dropped: dict[str, int],
) -> None:
    con.execute(
        'INSERT INTO loads (source, "key", loaded_at, rows_total, dropped) '
        "VALUES ('facts', ?, ?, ?, ?) ON CONFLICT (source, \"key\") "
        "DO UPDATE SET loaded_at = excluded.loaded_at, rows_total = excluded.rows_total, "
        "dropped = excluded.dropped",
        [ticker, client.now(), total, json.dumps(dropped)],
    )


def update_company(con: duckdb.DuckDBPyConnection, cik: str, submissions: dict[str, Any]) -> None:
    """Write the SIC code, the fiscal year end and the former names to each ticker of `cik`."""
    sic = str(submissions.get("sic") or "") or None
    year_end = str(submissions.get("fiscalYearEnd") or "") or None
    former = [
        str(item["name"])
        for item in submissions.get("formerNames") or []
        if isinstance(item, dict) and item.get("name")
    ]
    for ticker, aliases in con.execute(
        "SELECT ticker, aliases FROM companies WHERE cik = ?", [cik]
    ).fetchall():
        names = list(json.loads(aliases) if isinstance(aliases, str) else aliases or [])
        names += [name for name in former if name not in names]
        con.execute(
            "UPDATE companies SET sic = coalesce(?, sic), "
            "fiscal_year_end = coalesce(?, fiscal_year_end), aliases = ? WHERE ticker = ?",
            [sic, year_end, json.dumps(names), ticker],
        )


def read_document(
    client: Client, cik: str, archive: zipfile.ZipFile | None, cache_age: timedelta
) -> dict[str, Any]:
    """Return the company-facts document from the bulk archive, else from the API."""
    if archive is not None:
        document = edgar.read_member(archive, cik)
        if document is not None:
            return document
    return edgar.get_company_facts(client, cik, max_age=cache_age)


def read_rows(document: dict[str, Any]) -> "tuple[list[periods.Row], int]":
    """Return the rows of every taxonomy and the count of rows that do not parse."""
    rows: list[periods.Row] = []
    malformed = 0
    for taxonomy, concepts in (document.get("facts") or {}).items():
        for concept, body in concepts.items():
            for unit, items in (body.get("units") or {}).items():
                for item in items:
                    row = parse_row(f"{taxonomy}:{concept}", unit, item)
                    if row is None:
                        malformed += 1
                    else:
                        rows.append(row)
    return rows, malformed


def parse_row(tag: str, unit: str, item: dict[str, Any]) -> "periods.Row | None":
    try:
        value = float(item["val"])
        if not math.isfinite(value):
            return None
        return periods.Row(
            tag=tag,
            unit=unit,
            start=dt.date.fromisoformat(item["start"]) if item.get("start") else None,
            end=dt.date.fromisoformat(item["end"]),
            value=value,
            accession=str(item["accn"]),
            fy=int(item["fy"]) if item.get("fy") is not None else None,
            fp=item.get("fp"),
            form=str(item["form"]),
            filed=dt.date.fromisoformat(item["filed"]),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def index_tags(entries: "dict[str, MetricEntry]") -> dict[str, tuple[str, int]]:
    """Map each tag to its metric and the rank of the first entry that names it."""
    from thesischeck.tagmap import TagEntry

    index: dict[str, tuple[str, int]] = {}
    for name, entry in entries.items():
        for rank, item in enumerate(entry.entries):
            tags = [item.tag] if isinstance(item, TagEntry) else [t.tag for t in item.sum if t.tag]
            for tag in tags:
                index.setdefault(tag, (name, rank))
    return index


def build_records(
    cik: str, rows: "list[periods.Row]", entries: "dict[str, MetricEntry]", forms: Sequence[str]
) -> tuple[list[tuple[Any, ...]], Counter[str]]:
    """Filter, dedupe and label the rows. Return the table rows and the drop counts."""
    index = index_tags(entries)
    dropped: Counter[str] = Counter()
    mapped: list[periods.Row] = []
    for row in rows:
        target = index.get(row.tag)
        if target is None:
            dropped["tag"] += 1
        elif row.form not in forms:
            dropped["form"] += 1
        elif row.unit != entries[target[0]].unit:
            dropped["unit"] += 1
        else:
            mapped.append(row)
    windows = periods.find_windows(mapped)
    labeled: list[tuple[periods.Row, int, FiscalPeriod | None]] = []
    covers: list[periods.Row] = []
    reports: dict[str, tuple[dt.date, int]] = {}
    for row in dedupe(mapped):
        if entries[index[row.tag][0]].kind == "cover":
            covers.append(row)
            continue
        label = periods.label(row.start, row.end, windows)
        if label is None:
            dropped["no_period"] += 1
            continue
        labeled.append((row, *label))
        if row.accession not in reports or row.end > reports[row.accession][0]:
            reports[row.accession] = (row.end, label[0])
    # A cover value dates from the cover page, so it takes the fiscal year of its filing.
    for row in covers:
        if row.accession in reports:
            labeled.append((row, reports[row.accession][1], None))
        else:
            dropped["no_period"] += 1
    records: dict[str, tuple[Any, ...]] = {}
    for row, fiscal_year, fiscal_period in labeled:
        metric, rank = index[row.tag]
        fact_id = make_fact_id(cik, row)
        if fact_id in records:
            dropped["duplicate_fact"] += 1
            continue
        records[fact_id] = (
            fact_id,
            cik,
            metric,
            row.tag,
            rank,
            row.value,
            row.unit,
            row.start,
            row.end,
            fiscal_year,
            fiscal_period,
            row.form,
            row.filed,
            row.accession,
        )
    return list(records.values()), dropped


def dedupe(rows: "list[periods.Row]") -> "list[periods.Row]":
    """Keep the first filing of each value, and each later filing that changes it."""
    groups: dict[tuple[str, str, dt.date | None, dt.date], list[periods.Row]] = defaultdict(list)
    for row in rows:
        groups[(row.tag, row.unit, row.start, row.end)].append(row)
    kept: list[periods.Row] = []
    for group in groups.values():
        last: periods.Row | None = None
        for row in sorted(group, key=lambda r: (r.filed, r.accession)):
            if last is None or row.value != last.value:
                kept.append(row)
                last = row
    return kept


def make_fact_id(cik: str, row: "periods.Row") -> str:
    start = row.start.isoformat() if row.start else ""
    key = f"{cik}|{row.tag}|{row.unit}|{start}|{row.end.isoformat()}|{row.accession}"
    return hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:16]


def insert_facts(con: duckdb.DuckDBPyConnection, records: list[tuple[Any, ...]]) -> None:
    """Add the records. A stored fact keeps its value and takes the labels of its record."""
    if not records:
        return
    frame = pd.DataFrame(records, columns=FACT_COLUMNS).astype(
        {"fiscal_year": "Int64", "period_start": "object", "fiscal_period": "object"}
    )
    dates = ("period_start", "period_end", "known_at")
    columns = [f"CAST({c} AS DATE)" if c in dates else c for c in FACT_COLUMNS]
    con.register("new_facts", frame)
    try:
        con.execute(
            f"INSERT INTO facts ({', '.join(FACT_COLUMNS)}) "
            f"SELECT {', '.join(columns)} FROM new_facts ON CONFLICT (fact_id) "
            "DO UPDATE SET metric = excluded.metric, entry_rank = excluded.entry_rank, "
            "fiscal_year = excluded.fiscal_year, fiscal_period = excluded.fiscal_period"
        )
    finally:
        con.unregister("new_facts")


def select_entries(
    entries: "dict[str, MetricEntry]", metrics: Iterable[str]
) -> "list[MetricEntry]":
    chosen: list[MetricEntry] = []
    for name in metrics:
        if name not in entries:
            raise UnknownMetric(name)
        chosen.append(entries[name])
    return chosen


def read_facts(
    con: duckdb.DuckDBPyConnection, company: Company, as_of: dt.date | None
) -> list[Fact]:
    """Return every stored vintage of the company visible at `as_of`. Raise `NotLoaded`."""
    sql = "SELECT * FROM facts WHERE cik = ?"
    params: list[Any] = [company.cik]
    if as_of is not None:
        sql += " AND known_at <= ?"
        params.append(as_of)
    rows = store.fetch_dicts(con, sql, params)
    if not rows and count_facts(con, company.cik)[0] == 0:
        raise make_not_loaded(con, company.ticker)
    return [Fact.model_validate({**row, "ticker": company.ticker}) for row in rows]


def make_not_loaded(con: duckdb.DuckDBPyConnection, ticker: str) -> NotLoaded:
    """Return the error for a ticker without facts. If a load ran, the message names it."""
    row = con.execute(
        "SELECT loaded_at, dropped FROM loads WHERE source = 'facts' AND \"key\" = ?", [ticker]
    ).fetchone()
    if row is None:
        return NotLoaded("facts", ticker)
    reason = f"the facts load of {row[0]:%Y-%m-%d} stored no rows, dropped {row[1]}"
    return NotLoaded("facts", ticker, reason=reason)


def order_fact(fact: Fact) -> tuple[dt.date, str, dt.date, str, dt.date]:
    return (
        fact.period_end,
        fact.metric,
        fact.period_start or dt.date.min,
        fact.tag,
        fact.known_at,
    )


def pick_best(facts: list[Fact], entries: "dict[str, MetricEntry]") -> list[Fact]:
    """Keep one fact per metric and period: the best tag-map rank, then the newest vintage."""
    ranks = {tag: rank for tag, (_, rank) in index_tags(entries).items()}

    def score(fact: Fact) -> tuple[int, dt.date, str]:
        return (-ranks.get(fact.tag, len(ranks)), fact.known_at, fact.accession)

    best: dict[tuple[str, dt.date | None, dt.date], Fact] = {}
    for fact in facts:
        key = (fact.metric, fact.period_start, fact.period_end)
        held = best.get(key)
        if held is None or score(fact) > score(held):
            best[key] = fact
    return sorted(best.values(), key=order_fact)


def keep_newest(facts: list[Fact]) -> list[Fact]:
    """Keep the newest vintage of each metric, tag and period."""
    newest: dict[tuple[str, str, dt.date | None, dt.date], Fact] = {}
    for fact in facts:
        key = (fact.metric, fact.tag, fact.period_start, fact.period_end)
        old = newest.get(key)
        if old is None or (fact.known_at, fact.accession) > (old.known_at, old.accession):
            newest[key] = fact
    return sorted(newest.values(), key=order_fact)


def read_view(
    con: duckdb.DuckDBPyConnection,
    company: Company,
    as_of: dt.date | None,
    entries: "dict[str, MetricEntry]",
) -> View:
    rows = read_facts(con, company, as_of)
    facts = keep_newest(rows)
    quarters, years = build_grid(facts)
    accession_ends: dict[str, dt.date] = {}
    for fact in rows:
        entry = entries.get(fact.metric)
        if entry is not None and entry.kind != "cover":
            accession_ends[fact.accession] = max(
                accession_ends.get(fact.accession, fact.period_end), fact.period_end
            )
    return View(
        ticker=company.ticker,
        facts=facts,
        quarters=quarters,
        years=years,
        by_id={fact.fact_id: fact for fact in rows},
        accession_ends=accession_ends,
        splits=read_splits(con, company.ticker),
        entries=entries,
    )


def read_splits(con: duckdb.DuckDBPyConnection, ticker: str) -> list[dt.date]:
    from thesischeck import prices

    return [split.date for split in prices.get_splits(con, ticker)]


def pick_date(counter: Counter[dt.date] | None) -> dt.date | None:
    return counter.most_common(1)[0][0] if counter else None


def shift_year(day: dt.date) -> dt.date:
    try:
        return day.replace(year=day.year + 1)
    except ValueError:
        return day + timedelta(days=365)


def build_grid(facts: list[Fact]) -> tuple[list[Quarter], list[Year]]:
    """Return the quarter grid and the closed fiscal years that the visible facts span."""
    windows: dict[int, Counter[tuple[dt.date, dt.date]]] = defaultdict(Counter)
    starts: dict[int, Counter[dt.date]] = defaultdict(Counter)
    duration_ends: dict[int, dict[int, Counter[dt.date]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    instant_ends: dict[int, dict[int, Counter[dt.date]]] = defaultdict(lambda: defaultdict(Counter))
    present: set[int] = set()
    for fact in facts:
        year, period = fact.fiscal_year, fact.fiscal_period
        if year is None or period is None:
            continue
        if fact.period_start is None:
            index = (
                4
                if period == "FY"
                else int(period[1])
                if period in periods.QUARTERS.values()
                else 0
            )
            if index:
                instant_ends[year][index][fact.period_end] += 1
            continue
        present.add(year)
        if period == "FY":
            if periods.is_year(fact.period_start, fact.period_end):
                windows[year][(fact.period_start, fact.period_end)] += 1
        elif period in periods.YTD_PERIODS.values():
            index = next(i for i, p in periods.YTD_PERIODS.items() if p == period)
            starts[year][fact.period_start] += 1
            duration_ends[year][index][fact.period_end] += 1
        else:
            index = int(period[1])
            duration_ends[year][index][fact.period_end] += 1
            duration_ends[year][index - 1][fact.period_start - periods.ONE_DAY] += 1
    if not present:
        return [], []
    quarters: list[Quarter] = []
    years: list[Year] = []
    first, last = min(present), max(present)
    previous_end: dt.date | None = None
    for year in range(first, last + 1):
        window = windows[year].most_common(1)[0][0] if windows.get(year) else None
        start = window[0] if window else pick_date(starts.get(year))
        if start is None and previous_end is not None:
            start = previous_end + periods.ONE_DAY
        if start is None:
            continue
        end = window[1] if window else None
        if end is None and year < last:
            end = shift_year(start) - periods.ONE_DAY
        if end is not None:
            years.append(Year(year, start, end))
            count = 4
        else:
            known = [i for i in duration_ends[year] if duration_ends[year][i] and 1 <= i <= 3]
            count = max(known, default=0)
        length = periods.count_days(start, end) if end is not None else 364
        quarter_start = start
        for index in range(1, count + 1):
            quarter_end = (
                end
                if index == 4 and end is not None
                else pick_date(duration_ends[year].get(index))
                or pick_date(instant_ends[year].get(index))
                or start + timedelta(days=round(index * length / 4) - 1)
            )
            quarters.append(Quarter(year, index, quarter_start, quarter_end))
            quarter_start = quarter_end + periods.ONE_DAY
        previous_end = quarter_start - periods.ONE_DAY
    return quarters, years


def resolve_metric(view: View, entry: "MetricEntry") -> list[Value]:
    from thesischeck import tagmap

    return tagmap.resolve_with(view.facts, entry.name, view.entries)


def find_slot(view: View, value: Value) -> int | None:
    """Return the grid index of a quarterly value, by fiscal quarter, else by quarter end."""
    if value.fiscal_period in ("H1", "M9"):
        return None
    if value.fiscal_period == "FY" and value.period_start is not None:
        return None
    period = "Q4" if value.fiscal_period == "FY" else value.fiscal_period
    for index, quarter in enumerate(view.quarters):
        if quarter.fiscal_year == value.fiscal_year and periods.QUARTERS[quarter.index] == period:
            return index
    for index, quarter in enumerate(view.quarters):
        if periods.is_near(quarter.end, value.period_end):
            return index
    return None


def label_cover(view: View, value: Value) -> Value:
    """Give a cover value the fiscal quarter of the filing that reports it."""
    ends = [
        view.accession_ends[view.by_id[i].accession]
        for i in value.ids
        if i in view.by_id and view.by_id[i].accession in view.accession_ends
    ]
    if not ends:
        return value
    quarter = next((q for q in view.quarters if periods.is_near(q.end, max(ends))), None)
    if quarter is None:
        return value
    return value.model_copy(
        update={
            "fiscal_year": quarter.fiscal_year,
            "fiscal_period": periods.QUARTERS[quarter.index],
            "fiscal_label": quarter.label,
        }
    )


def is_better(new: Value, old: Value) -> bool:
    return (new.value is not None, new.known_at or dt.date.min) > (
        old.value is not None,
        old.known_at or dt.date.min,
    )


def make_missing(view: View, entry: "MetricEntry", quarter: Quarter) -> Value:
    point = entry.kind in periods.POINT_KINDS
    return Value(
        ticker=view.ticker,
        metric=entry.name,
        value=None,
        unit=entry.unit,
        period="point" if point else "Q",
        period_start=None if point else quarter.start,
        period_end=quarter.end,
        fiscal_year=quarter.fiscal_year,
        fiscal_period=periods.QUARTERS[quarter.index],
        fiscal_label=quarter.label,
        formula_id="missing",
        warnings=[f"missing_input:{entry.name}"],
    )


def make_quarters(view: View, entry: "MetricEntry", resolved: list[Value]) -> list[Value]:
    """Return one value per grid quarter. A quarter without a value holds `value=None`."""
    if entry.kind == "cover":
        resolved = [label_cover(view, value) for value in resolved]
    slots: list[Value | None] = [None] * len(view.quarters)
    for value in periods.derive_quarters(resolved, entry.kind):
        index = find_slot(view, value)
        if index is None:
            continue
        current = slots[index]
        if current is None or is_better(value, current):
            slots[index] = value
    return [
        make_missing(view, entry, quarter)
        if value is None
        else check_splits(
            view,
            value.model_copy(
                update={
                    "ticker": view.ticker,
                    "period_end": quarter.end,
                    "fiscal_year": quarter.fiscal_year,
                    "fiscal_period": periods.QUARTERS[quarter.index],
                    "fiscal_label": quarter.label,
                }
            ),
            entry.kind,
        )
        for quarter, value in zip(view.quarters, slots, strict=True)
    ]


def make_annual(
    view: View, entry: "MetricEntry", resolved: list[Value], quarters: list[Value]
) -> list[Value]:
    """Return one value per closed fiscal year."""
    result: list[Value] = []
    for window in view.years:
        labels = {
            "ticker": view.ticker,
            "period_end": window.end,
            "fiscal_year": window.fiscal_year,
            "fiscal_period": "FY",
            "fiscal_label": f"FY{window.fiscal_year}",
        }
        if entry.kind in periods.POINT_KINDS:
            found = next(
                (
                    q
                    for q in quarters
                    if q.fiscal_year == window.fiscal_year and q.fiscal_period == "Q4"
                ),
                None,
            )
        else:
            found = next(
                (
                    v
                    for v in resolved
                    if v.period_start is not None
                    and v.value is not None
                    and periods.is_near(v.period_start, window.start)
                    and periods.is_near(v.period_end, window.end)
                ),
                None,
            )
        if found is None:
            missing = make_missing(
                view, entry, Quarter(window.fiscal_year, 4, window.start, window.end)
            )
            found = missing.model_copy(update={"period_start": None})
        period = "point" if entry.kind in periods.POINT_KINDS else "FY"
        result.append(found.model_copy(update={**labels, "period": period}))
    return result


def sum_quarters(view: View, quarters: list[Value], kind: Kind) -> Value:
    """Return `periods.sum_ttm` of `quarters`, checked for splits between the input filings.

    A None result keeps the warnings of every input quarter.
    """
    total = periods.sum_ttm(quarters, kind)
    if total.value is not None:
        return check_splits(view, total, kind)
    warnings = periods.merge([total.warnings, *(q.warnings for q in quarters)])
    return total.model_copy(update={"warnings": warnings})


def check_splits(view: View, value: Value, kind: Kind) -> Value:
    known = [view.by_id[i].known_at for i in value.ids if i in view.by_id]
    return periods.check_splits(value, known, view.splits, kind)


def make_series(view: View, entry: "MetricEntry", freq: Freq) -> list[Value]:
    resolved = resolve_metric(view, entry)
    quarters = make_quarters(view, entry, resolved)
    if freq == "quarter":
        return quarters
    if freq == "annual":
        return make_annual(view, entry, resolved, quarters)
    return [
        sum_quarters(view, quarters[i - 3 : i + 1], entry.kind) for i in range(3, len(quarters))
    ]


def make_periods(view: View, freq: Freq) -> list[Period]:
    if freq == "annual":
        return [
            Period(
                fiscal_year=w.fiscal_year,
                fiscal_period="FY",
                period_end=w.end,
                label=f"FY{w.fiscal_year}",
            )
            for w in view.years
        ]
    quarters = view.quarters if freq == "quarter" else view.quarters[3:]
    prefix = "" if freq == "quarter" else "TTM "
    return [
        Period(
            fiscal_year=q.fiscal_year,
            fiscal_period=periods.QUARTERS[q.index],
            period_end=q.end,
            label=prefix + q.label,
        )
        for q in quarters
    ]


def take_last[T](items: list[T], n: int | None) -> list[T]:
    return items if n is None else items[max(len(items) - n, 0) :]


def read_rank(value: Value) -> int:
    if value.formula_id.startswith("sum:"):
        return int(value.formula_id.rsplit(":", 1)[1])
    for warning in value.warnings:
        if warning.startswith("fallback:"):
            return int(warning.split(":", 1)[1])
    return 0


def cover_metric(view: View | None, company: Company, entry: "MetricEntry") -> Coverage:
    """Return the coverage of one metric. An unloaded ticker counts as missing."""
    found = [v for v in resolve_metric(view, entry) if v.value is not None] if view else []
    if not found:
        sic = company.sic or ""
        excluded = bool(sic) and any(sic.startswith(p) for p in entry.not_applicable_sic)
        return Coverage(
            ticker=company.ticker,
            metric=entry.name,
            periods_found=0,
            status="not_applicable" if excluded else "missing",
        )
    newest = max(found, key=lambda v: (v.period_end, v.known_at or dt.date.min))
    rank = read_rank(newest)
    if newest.formula_id.startswith("sum:"):
        tag = newest.formula_id
    else:
        tags = [view.by_id[i].tag for i in newest.ids if view and i in view.by_id]
        tag = tags[0] if tags else None
    return Coverage(
        ticker=company.ticker,
        metric=entry.name,
        periods_found=len({(v.period_start, v.period_end) for v in found}),
        first_period_end=min(v.period_end for v in found),
        last_period_end=max(v.period_end for v in found),
        tag_used=tag,
        rank_used=rank,
        status="ok" if rank == 0 else "fallback",
    )
