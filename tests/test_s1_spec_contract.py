import datetime as dt
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

import duckdb
import httpx
import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from thesischeck import (
    cli,
    companies,
    edgar,
    facts,
    fetch,
    macro,
    periods,
    prices,
    tagmap,
)

SIGNATURES: list[tuple[Callable[..., Any], str]] = [
    (companies.load_companies, "(con, client, *, max_age=None)"),
    (companies.get_company, "(con, ticker)"),
    (companies.find_company, "(con, name)"),
    (companies.get_universe, "(con)"),
    (prices.load, "(con, client, tickers, *, start=None, max_age=None)"),
    (prices.get_prices, "(con, ticker, *, start=None, end=None, as_of=None)"),
    (prices.get_price, "(con, ticker, *, as_of=None)"),
    (prices.get_splits, "(con, ticker)"),
    (macro.load, "(con, client, names=None, *, max_age=None)"),
    (macro.get_series, "(con, name, *, start=None, end=None, as_of=None)"),
    (macro.get_value, "(con, name, *, as_of=None)"),
    (periods.derive_quarters, "(values, kind)"),
    (periods.sum_ttm, "(quarters, kind)"),
    (tagmap.load_map, "()"),
    (tagmap.list_defs, "()"),
    (tagmap.resolve, "(rows, metric)"),
    (edgar.get, "(client, url, *, max_age=None)"),
    (edgar.get_cik, "(con, client, ticker)"),
    (edgar.get_company_facts, "(client, cik, *, max_age=datetime.timedelta(days=1))"),
    (edgar.get_submissions, "(client, cik, *, max_age=datetime.timedelta(days=1))"),
    (edgar.read_bulk, "(path, ciks)"),
    (facts.load, "(con, client, tickers, *, bulk=None, max_age=None)"),
    (facts.list_metrics, "()"),
    (
        facts.get_facts,
        "(con, ticker, metrics=None, *, as_of=None, start=None, end=None, vintages=False)",
    ),
    (facts.get_fact, "(con, fact_id)"),
    (facts.as_of, "(facts, day)"),
    (facts.get_quarters, "(con, ticker, metrics=None, *, as_of=None, n=None)"),
    (facts.get_series, "(con, ticker, metric, *, freq='quarter', as_of=None, n=None)"),
    (facts.ttm, "(con, ticker, metric, *, as_of=None)"),
    (facts.get_statements, "(con, ticker, *, freq='quarter', as_of=None, n=5)"),
    (facts.get_coverage, "(con, tickers=None)"),
    (fetch.connect, "(cfg, con=None, *, transport=None)"),
    (
        fetch.Client.get,
        "(self, url, *, source, params=None, headers=None, secret_params=(), "
        "max_age=None, public_only=False, max_redirects=5, max_bytes=None, "
        "secret_headers=(), validate=None)",
    ),
    (
        fetch.Client.post,
        "(self, url, *, source, json, headers=None, secret_headers=(), max_age=None)",
    ),
    (fetch.Client.log, "(self, *, source, host, path, status, size, cache_hit)"),
]


def names_and_defaults(func: Callable[..., Any]) -> str:
    """Render a signature without annotations, so it compares with the spec text."""
    parts: list[str] = []
    seen_keyword_only = False
    for param in inspect.signature(func).parameters.values():
        if param.kind is inspect.Parameter.KEYWORD_ONLY and not seen_keyword_only:
            parts.append("*")
            seen_keyword_only = True
        default = "" if param.default is inspect.Parameter.empty else f"={param.default!r}"
        parts.append(f"{param.name}{default}")
    return "(" + ", ".join(parts) + ")"


@pytest.mark.parametrize(
    ("func", "expected"), SIGNATURES, ids=[f.__qualname__ for f, _ in SIGNATURES]
)
def test_signature_matches_spec(func: Callable[..., Any], expected: str):
    assert names_and_defaults(func) == expected


def test_fetch_get_has_secret_params_and_source():
    params = inspect.signature(fetch.Client.get).parameters

    assert params["secret_params"].default == ()
    assert params["source"].kind is inspect.Parameter.KEYWORD_ONLY


def test_client_is_an_httpx_client_with_its_own_methods():
    assert issubclass(fetch.Client, httpx.Client)
    for name in ("get", "post", "log"):
        assert name in vars(fetch.Client)


RECORDS: list[tuple[type[BaseModel], list[str]]] = [
    (
        facts.Fact,
        [
            "fact_id",
            "ticker",
            "metric",
            "value",
            "unit",
            "period_start",
            "period_end",
            "fiscal_year",
            "fiscal_period",
            "fiscal_label",
            "form",
            "known_at",
            "accession",
            "tag",
        ],
    ),
    (
        facts.Value,
        [
            "ticker",
            "metric",
            "value",
            "unit",
            "period",
            "period_start",
            "period_end",
            "fiscal_year",
            "fiscal_period",
            "fiscal_label",
            "known_at",
            "formula_id",
            "ids",
            "warnings",
        ],
    ),
    (facts.MetricDef, ["name", "label", "statement", "kind", "unit"]),
    (facts.Period, ["fiscal_year", "fiscal_period", "period_end", "label"]),
    (facts.Line, ["metric", "label", "unit", "cells"]),
    (
        facts.Statements,
        [
            "ticker",
            "freq",
            "as_of",
            "periods",
            "income",
            "cash_flow",
            "balance",
            "other",
        ],
    ),
    (
        facts.Coverage,
        [
            "ticker",
            "metric",
            "periods_found",
            "first_period_end",
            "last_period_end",
            "tag_used",
            "rank_used",
            "status",
        ],
    ),
    (
        facts.LoadResult,
        [
            "source",
            "key",
            "skipped",
            "rows_added",
            "rows_total",
            "dropped",
            "latest_known_at",
            "warnings",
        ],
    ),
    (
        companies.Company,
        [
            "ticker",
            "cik",
            "name",
            "aliases",
            "sic",
            "sector",
            "sector_etf",
            "fiscal_year_end",
            "in_universe",
        ],
    ),
    (
        prices.PriceBar,
        [
            "bar_id",
            "ticker",
            "date",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume",
        ],
    ),
    (prices.Split, ["ticker", "date", "ratio"]),
    (macro.MacroPoint, ["point_id", "name", "date", "value", "known_at"]),
    (fetch.Response, ["status", "content", "url", "headers", "cache_hit", "fetched_at"]),
]


@pytest.mark.parametrize(("model", "names"), RECORDS, ids=[model.__name__ for model, _ in RECORDS])
def test_record_fields_match_spec(model: type[BaseModel], names: list[str]):
    actual = set(model.model_fields) | set(model.model_computed_fields)

    assert actual == set(names)


def test_facts_reexports_company_api():
    for name in (
        "Company",
        "load_companies",
        "get_company",
        "find_company",
        "get_universe",
        "Coverage",
        "LoadResult",
        "NotLoaded",
        "UnknownTicker",
        "UnknownMetric",
    ):
        assert getattr(facts, name) is getattr(companies, name)


def test_known_at_is_a_date_field_on_point_in_time_records():
    for model in (facts.Fact, facts.Value, macro.MacroPoint):
        assert model.model_fields["known_at"].annotation in (dt.date, dt.date | None)


def table_columns(ddl: str, table: str) -> tuple[list[str], list[str]]:
    con = duckdb.connect(":memory:")
    con.execute(ddl)
    rows = con.execute(f"PRAGMA table_info('{table}')").fetchall()
    columns = [row[1] for row in rows]
    primary_key = [row[1] for row in rows if row[5]]
    return columns, primary_key


TABLES = [
    (
        facts.DDL,
        "facts",
        [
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
        ],
        ["fact_id"],
    ),
    (
        prices.DDL,
        "prices",
        ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"],
        ["ticker", "date"],
    ),
    (prices.DDL, "splits", ["ticker", "date", "ratio"], ["ticker", "date"]),
    (
        macro.DDL,
        "macro",
        ["name", "series_id", "date", "value", "known_at"],
        ["name", "date"],
    ),
    (
        companies.DDL,
        "companies",
        [
            "ticker",
            "cik",
            "name",
            "aliases",
            "sic",
            "sector",
            "fiscal_year_end",
            "in_universe",
        ],
        ["ticker"],
    ),
    (
        companies.DDL,
        "loads",
        ["source", "key", "loaded_at", "rows_total", "dropped"],
        ["source", "key"],
    ),
    (
        fetch.DDL,
        "outbound",
        ["called_at", "source", "host", "path", "status", "size", "cache_hit"],
        [],
    ),
]


@pytest.mark.parametrize(
    ("ddl", "table", "columns", "primary_key"), TABLES, ids=[t[1] for t in TABLES]
)
def test_table_matches_spec(ddl: str, table: str, columns: list[str], primary_key: list[str]):
    actual_columns, actual_key = table_columns(ddl, table)

    assert actual_columns == columns
    assert actual_key == primary_key


def test_outbound_stores_no_url_or_query():
    columns, _ = table_columns(fetch.DDL, "outbound")

    assert not {"url", "query", "params"} & set(columns)


def test_tagmap_kind_allows_the_five_kinds():
    for model in (tagmap.MetricEntry, facts.MetricDef):
        assert len(get_args(model.model_fields["kind"].annotation)) == 5


def test_eval_fundamentals_reaches_the_generic_eval_command(tmp_path: Path, memory_spans):
    path = tmp_path / "tc.toml"
    path.write_text(
        'store_path = "s.duckdb"\ncache_path = "c"\n[models]\n'
        + "\n".join(f'{r} = "fake/{r}"' for r in ("parse", "extract", "research", "write"))
        + '\nchat = "fake/chat"\njudge = "fake/judge"\nembed = "fake/embed"\n',
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli.build_cli(), ["eval", "fundamentals", "--config", str(path)])

    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    assert "fundamentals  none  prompt none" in result.output or "record.py" in result.output
