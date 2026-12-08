import datetime as dt
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, get_args

import duckdb
import httpx
import typer
from rich.console import Console
from rich.table import Table

from thesischeck import api_facts, cli, facts, fetch, macro, prices, store
from thesischeck.api_facts import LoadSourceName
from thesischeck.companies import LoadResult, NotLoaded, UnknownMetric, UnknownTicker
from thesischeck.config import Config, ConfigError, load_config
from thesischeck.facts import Freq, Line, Statements, Value

app = typer.Typer(name=None)

LOAD_ERRORS = (
    ConfigError,
    NotLoaded,
    UnknownTicker,
    UnknownMetric,
    fetch.OfflineMiss,
    fetch.NotFound,
    fetch.Refused,
    fetch.TooLarge,
    fetch.BadBody,
    zipfile.BadZipFile,
)
STORE_IN_USE = "the store is in use by another tc process"
TABLE_TITLES = (
    ("income", "Income statement"),
    ("cash_flow", "Cash flow statement"),
    ("balance", "Balance sheet"),
)
TAIL_ROWS = 10
MILLION = 1_000_000.0
UNIVERSE_MAX_AGE = dt.timedelta(days=1)


class LoadFailed(Exception):
    """A load failed. The message is one line for the user."""


def print_error(message: str) -> None:
    # A ticker, a series name or a path may hold text such as "[/red]", so markup stays off.
    Console(stderr=True).print(message, style="red", markup=False, highlight=False)


def read_config(path: Path | None) -> Config:
    try:
        return load_config(path)
    except ConfigError as error:
        print_error(str(error))
        raise typer.Exit(code=2) from error


def fail(message: str, code: int = 1) -> typer.Exit:
    print_error(message)
    return typer.Exit(code=code)


@contextmanager
def open_store(config: Config) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a connection to the store file. Raise `typer.Exit` if another process holds it."""
    try:
        con = store.connect(config.store_path)
    except duckdb.IOException as error:
        raise fail(STORE_IN_USE) from error
    try:
        yield con
    finally:
        con.close()


def list_errors(results: list[LoadResult]) -> list[str]:
    return [w for result in results for w in result.warnings if w.startswith("error:")]


def parse_day(text: str | None, option: str) -> dt.date | None:
    if text is None:
        return None
    try:
        return dt.date.fromisoformat(text)
    except ValueError as error:
        raise typer.BadParameter(
            f"{text} is not a date (YYYY-MM-DD).", param_hint=option
        ) from error


def load_through(
    config: Config,
    tickers: list[str],
    sources: list[LoadSourceName],
    *,
    bulk: Path | None = None,
    max_age_days: int | None = None,
) -> list[LoadResult]:
    """Load through the API when `tc serve` runs, else write the store file.

    A `bulk` load always writes the store file. A ticker or series that fails is a result
    with an `error:` warning. Raise `LoadFailed` with a one-line message when the whole load fails.
    Raise `typer.Exit` if another process holds the store file.
    """
    api = None if bulk is not None else cli.get_client(config)
    if api is not None:
        return load_through_api(api, tickers, sources, max_age_days)
    max_age = None if max_age_days is None else dt.timedelta(days=max_age_days)
    with open_store(config) as con:
        try:
            with fetch.connect(config, con) as client:
                return api_facts.load_sources(
                    con, client, tickers, sources, bulk=bulk, max_age=max_age
                )
        except LOAD_ERRORS as error:
            raise LoadFailed(str(error)) from error


def load_through_api(
    api: httpx.Client, tickers: list[str], sources: list[LoadSourceName], max_age_days: int | None
) -> list[LoadResult]:
    """POST the load to `tc serve` and close `api`. Raise `LoadFailed` with a one-line message."""
    body = {"tickers": tickers, "sources": sources, "max_age_days": max_age_days}
    # A load of the universe runs for many minutes, so the read has no timeout.
    limit = cli.CLIENT_TIMEOUT_S
    try:
        response = api.post("/load", json=body, timeout=(limit, None, limit, limit))
        if response.is_error:
            raise LoadFailed(read_detail(response))
        return api_facts.LoadPage.model_validate(response.json()).items
    except httpx.HTTPError as error:
        raise LoadFailed(f"The API call failed: {str(error) or type(error).__name__}") from error
    finally:
        api.close()


def read_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    return str(detail) if detail else response.reason_phrase


def format_load(result: LoadResult) -> str:
    parts = [
        f"{result.source}  {result.key}",
        f"skipped {str(result.skipped).lower()}",
        f"added {result.rows_added}",
        f"total {result.rows_total}",
        f"latest_known_at {result.latest_known_at or 'n/a'}",
    ]
    if result.dropped:
        parts.append("dropped " + ",".join(f"{k}={v}" for k, v in sorted(result.dropped.items())))
    if result.warnings:
        parts.append("warnings " + ",".join(result.warnings))
    return "  ".join(parts)


def read_statements(
    config: Config, ticker: str, freq: Freq, n: int, as_of: dt.date | None
) -> Statements:
    with open_store(config) as con:
        return facts.get_statements(con, ticker, freq=freq, as_of=as_of, n=n)


def format_cell(cell: Value, unit: str) -> str:
    if cell.value is None:
        return f"n/a {cell.warnings[0]}" if cell.warnings else "n/a"
    if unit == "USD/shares":
        return f"{cell.value:,.2f}"
    return f"{cell.value / MILLION:,.1f}"


def format_label(line: Line) -> str:
    return line.label if line.unit == "USD" else f"{line.label} ({line.unit})"


def build_table(title: str, lines: list[Line], statements: Statements) -> Table:
    table = Table(title=f"{title}  {statements.ticker}  USD and shares in millions")
    table.add_column("Line item", overflow="fold")
    for period in statements.periods:
        table.add_column(period.label, justify="right", no_wrap=True)
    for line in lines:
        cells = [format_cell(cell, line.unit) for cell in line.cells]
        table.add_row(format_label(line), *cells)
    return table


@app.command("load")
def load_command(
    tickers: Annotated[list[str] | None, typer.Argument(help="Tickers to load.")] = None,
    facts_flag: Annotated[bool, typer.Option("--facts", help="Load filed facts.")] = False,
    prices_flag: Annotated[bool, typer.Option("--prices", help="Load daily prices.")] = False,
    macro_flag: Annotated[bool, typer.Option("--macro", help="Load macro series.")] = False,
    bulk: Annotated[
        Path | None,
        typer.Option(
            "--bulk", exists=True, dir_okay=False, help="SEC company-facts archive to read."
        ),
    ] = None,
    universe: Annotated[
        bool, typer.Option("--universe", help="Add every universe ticker.")
    ] = False,
    max_age_days: Annotated[
        int | None, typer.Option("--max-age-days", min=0, help="Skip data younger than this.")
    ] = None,
    config_path: cli.ConfigOption = None,
) -> None:
    """Load facts, prices and macro series. No source flag loads all three.

    Print one line per ticker or series. Exit 1 if any line has an `error:` warning.
    """
    config = read_config(config_path)
    chosen: list[LoadSourceName] = [
        source
        for source, flag in zip(
            get_args(LoadSourceName), (facts_flag, prices_flag, macro_flag), strict=True
        )
        if flag
    ] or list(get_args(LoadSourceName))
    names = list(tickers or [])
    try:
        if universe:
            names += load_universe(config)
        results = load_through(config, names, chosen, bulk=bulk, max_age_days=max_age_days)
    except LoadFailed as error:
        raise fail(str(error)) from error
    for result in results:
        typer.echo(format_load(result))
    if list_errors(results):
        raise typer.Exit(code=1)


def load_universe(config: Config) -> list[str]:
    """Load the companies if the universe file or the SEC list changed, then return the universe.

    Raise `LoadFailed` with a one-line message. Raise `typer.Exit` if the store file is in use.
    """
    with open_store(config) as con:
        try:
            with fetch.connect(config, con) as client:
                facts.load_companies(con, client, max_age=UNIVERSE_MAX_AGE)
            return facts.get_universe(con)
        except LOAD_ERRORS as error:
            raise LoadFailed(str(error)) from error


@app.command("facts")
def facts_command(
    ticker: Annotated[str, typer.Argument(help="Ticker symbol.")],
    annual: Annotated[bool, typer.Option("--annual", help="Show fiscal years.")] = False,
    ttm: Annotated[bool, typer.Option("--ttm", help="Show trailing twelve months.")] = False,
    n: Annotated[int, typer.Option("-n", min=1, help="Number of periods.")] = 5,
    as_of: Annotated[
        str | None, typer.Option("--as-of", help="Show what was known on this date.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the Statements JSON.")] = False,
    config_path: cli.ConfigOption = None,
) -> None:
    """Print the income statement, the cash flow statement and the balance sheet.

    Load the facts first when the store has none for the ticker.
    """
    if annual and ttm:
        raise typer.BadParameter("Use --annual or --ttm, not both.")
    freq: Freq = "annual" if annual else "ttm" if ttm else "quarter"
    day = parse_day(as_of, "--as-of")
    config = read_config(config_path)
    try:
        try:
            statements = read_statements(config, ticker, freq, n, day)
        except NotLoaded:
            errors = list_errors(load_through(config, [ticker], ["facts"]))
            if errors:
                raise LoadFailed(f"the facts load gave {', '.join(errors)}") from None
            statements = read_statements(config, ticker, freq, n, day)
    except UnknownTicker as error:
        raise fail(str(error)) from error
    except LoadFailed as error:
        raise fail(f"Cannot load {ticker}: {error}") from error
    except LOAD_ERRORS as error:
        raise fail(f"Cannot show {ticker}: {error}") from error
    if as_json:
        typer.echo(statements.model_dump_json(indent=2))
        return
    console = Console()
    for group, title in TABLE_TITLES:
        console.print(build_table(title, getattr(statements, group), statements))


@app.command("prices")
def prices_command(
    ticker: Annotated[str, typer.Argument(help="Ticker symbol.")],
    start: Annotated[str | None, typer.Option("--start", help="First date.")] = None,
    end: Annotated[str | None, typer.Option("--end", help="Last date.")] = None,
    config_path: cli.ConfigOption = None,
) -> None:
    """Print the last daily bars and the splits."""
    first, last = parse_day(start, "--start"), parse_day(end, "--end")
    config = read_config(config_path)
    with open_store(config) as con:
        try:
            frame = prices.get_prices(con, ticker, start=first, end=last)
            splits = prices.get_splits(con, ticker)
        except LOAD_ERRORS as error:
            raise fail(str(error)) from error
    bars = Table(title=f"Last bars  {ticker}")
    columns = list(frame.columns)
    for column in columns:
        bars.add_column(column, justify="left" if column == "date" else "right")
    for row in frame.tail(TAIL_ROWS).itertuples(index=False):
        bars.add_row(*(str(value) for value in row))
    split_table = Table(title=f"Splits  {ticker}")
    split_table.add_column("date")
    split_table.add_column("ratio", justify="right")
    for split in splits:
        split_table.add_row(split.date.isoformat(), f"{split.ratio:g}")
    console = Console()
    console.print(bars)
    console.print(split_table)


@app.command("macro")
def macro_command(
    name: Annotated[str, typer.Argument(help="Series name, for example us10y.")],
    config_path: cli.ConfigOption = None,
) -> None:
    """Print the last values of a macro series."""
    config = read_config(config_path)
    with open_store(config) as con:
        try:
            frame = macro.get_series(con, name)
        except LOAD_ERRORS as error:
            raise fail(str(error)) from error
    table = Table(title=f"Last values  {name}")
    for column in frame.columns:
        table.add_column(column, justify="left" if column != "value" else "right")
    for row in frame.tail(TAIL_ROWS).itertuples(index=False):
        table.add_row(*(str(value) for value in row))
    Console().print(table)


@app.command("coverage")
def coverage_command(
    tickers: Annotated[list[str] | None, typer.Argument(help="Tickers. Default: universe.")] = None,
    config_path: cli.ConfigOption = None,
) -> None:
    """Print the coverage report.

    Without tickers, load the companies first if the universe file or the SEC list changed.
    If a ticker or the universe cannot be loaded, print the message and exit 0.
    """
    config = read_config(config_path)
    try:
        names = tickers or load_universe(config)
        with open_store(config) as con:
            rows = facts.get_coverage(con, names)
    except (LoadFailed, *LOAD_ERRORS) as error:
        print_error(str(error))
        return
    table = Table(title="Coverage")
    for column in ("Ticker", "Metric", "Periods", "First", "Last", "Tag", "Rank", "Status"):
        table.add_column(column)
    for row in rows:
        table.add_row(
            row.ticker,
            row.metric,
            str(row.periods_found),
            str(row.first_period_end or "n/a"),
            str(row.last_period_end or "n/a"),
            row.tag_used or "n/a",
            "n/a" if row.rank_used is None else str(row.rank_used),
            row.status,
        )
    Console().print(table)
