import datetime as dt
import json

import duckdb
import pandas as pd
from pydantic import BaseModel, computed_field

from thesischeck import store
from thesischeck.companies import ITEM_ERRORS, LoadResult, NotLoaded, clean_ticker, name_error
from thesischeck.fetch import Client, OfflineMiss

DDL = """
CREATE TABLE IF NOT EXISTS prices (
    ticker VARCHAR NOT NULL,
    "date" DATE NOT NULL,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,
    adj_close DOUBLE NOT NULL,
    volume BIGINT NOT NULL,
    PRIMARY KEY (ticker, "date")
);
CREATE TABLE IF NOT EXISTS splits (
    ticker VARCHAR NOT NULL,
    "date" DATE NOT NULL,
    ratio DOUBLE NOT NULL,
    PRIMARY KEY (ticker, "date")
);
"""

SOURCE = "yfinance"
SOURCE_HOST = "query2.finance.yahoo.com"
SOURCE_COLUMNS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}
PRICE_COLUMNS = ("open", "high", "low", "close")


class PriceBar(BaseModel):
    ticker: str
    date: dt.date
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: int

    @computed_field
    @property
    def bar_id(self) -> str:
        return f"price:{self.ticker}:{self.date.isoformat()}"


class Split(BaseModel):
    ticker: str
    date: dt.date
    ratio: float


class DownloadError(RuntimeError):
    """The price download failed."""

    def __init__(self, ticker: str, error: Exception) -> None:
        super().__init__(f"price download failed for {ticker}: {type(error).__name__}: {error}")
        self.ticker = ticker


def load(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    tickers: list[str],
    *,
    start: dt.date | None = None,
    max_age: dt.timedelta | None = None,
) -> list[LoadResult]:
    """Fetch daily bars and splits for each ticker and store them.

    Return one `LoadResult` per ticker. A ticker with data fresher than `max_age` is skipped.
    The download starts at `start` (default: `client.cfg.prices.start`) or at the
    oldest stored bar, whichever is earlier. So a new split rewrites every stored bar.
    A ticker whose download fails gets the warning `error:<reason>` and adds no rows.
    The load goes on with the next ticker.
    """
    first = start if start is not None else client.cfg.prices.start
    return [_load_ticker(con, client, clean_ticker(ticker), first, max_age) for ticker in tickers]


def _load_ticker(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    ticker: str,
    start: dt.date,
    max_age: dt.timedelta | None,
) -> LoadResult:
    rows_before, oldest, latest = _count_bars(con, ticker)
    result = LoadResult(
        source="prices",
        key=ticker,
        skipped=False,
        rows_added=0,
        rows_total=rows_before,
        dropped={},
        latest_known_at=latest,
    )
    if max_age is not None and _is_fresh(con, client, ticker, max_age):
        return result.model_copy(update={"skipped": True})

    try:
        frame = _fetch(client, ticker, min(start, oldest) if oldest else start)
    except (*ITEM_ERRORS, DownloadError) as error:
        return result.model_copy(update={"warnings": [name_error(error)]})
    if frame.empty:
        return result.model_copy(update={"warnings": ["no_data"]})

    splits = _read_splits(ticker, frame)
    bars, missing = _to_bars(ticker, frame, splits)
    known = {split.date for split in get_splits(con, ticker)}
    rewrite = rows_before > 0 and any(split.date not in known for split in splits)
    dropped = {"missing": missing} if missing else {}
    rows_added = _write(con, client, ticker, bars, splits, rewrite=rewrite, dropped=dropped)

    rows_total, _, latest = _count_bars(con, ticker)
    return result.model_copy(
        update={
            "rows_added": rows_added,
            "rows_total": rows_total,
            "dropped": dropped,
            "latest_known_at": latest,
        }
    )


def _fetch(client: Client, ticker: str, start: dt.date) -> pd.DataFrame:
    """Return the source frame. Raise `OfflineMiss` in offline mode, `DownloadError` on failure.

    yfinance hides the HTTP status and the response size. So the log row has status 200
    when the frame has rows, else 0, and its size is always 0.
    The cookie, crumb, time zone and symbol check requests of a download get no `outbound` row.
    """
    if client.cfg.fetch.offline:
        raise OfflineMiss(f"https://{SOURCE_HOST}/v8/finance/chart/{ticker}")
    client.wait(SOURCE)
    status = 0
    try:
        try:
            frame = _download(ticker, start)
        except Exception as error:
            # yfinance raises many error types, and none of them should stop the other tickers.
            raise DownloadError(ticker, error) from error
        status = 0 if frame.empty else 200
        return frame
    finally:
        client.log(
            source=SOURCE,
            host=SOURCE_HOST,
            path=f"/v8/finance/chart/{ticker}",
            status=status,
            size=0,
            cache_hit=False,
        )


def _download(symbol: str, start: dt.date) -> pd.DataFrame:
    """Return the source frame for `symbol`, from `start` to today.

    The frame has one row per trading day, indexed by date. It holds the keys of
    `SOURCE_COLUMNS` and `Stock Splits` (0 on a day without a split). Its prices and volume
    are adjusted for every split up to today. It is empty when Yahoo has no data for `symbol`.
    Any other failure raises the error of yfinance.
    """
    # yfinance is slow to import, and only a download needs it.
    import yfinance
    from yfinance.exceptions import YFPricesMissingError, YFTzMissingError

    source = yfinance.Ticker(symbol)
    try:
        # `raise_errors` is deprecated, but its replacement is a global setting of yfinance.
        return source.history(
            start=start.isoformat(),
            interval="1d",
            auto_adjust=False,
            actions=True,
            raise_errors=True,
        )
    except YFPricesMissingError:
        return pd.DataFrame()
    except YFTzMissingError:
        # yfinance gives this error for an unknown symbol and for a failed time zone request.
        # A request by period needs no time zone, so its error tells the two apart.
        try:
            source.history(period="1d", raise_errors=True)
        except YFPricesMissingError:
            return pd.DataFrame()
        raise


def _read_splits(ticker: str, frame: pd.DataFrame) -> list[Split]:
    if "Stock Splits" not in frame.columns:
        return []
    days = pd.DatetimeIndex(frame.index).date
    return [
        Split(ticker=ticker, date=day, ratio=float(ratio))
        for day, ratio in zip(days, frame["Stock Splits"], strict=True)
        if ratio > 0
    ]


def _to_bars(ticker: str, frame: pd.DataFrame, splits: list[Split]) -> tuple[pd.DataFrame, int]:
    """Return the as-traded bars of a source frame and the count of rows with a missing value.

    A bar is scaled by F, the product of the ratios of all splits dated after the bar:
    prices times F, volume divided by F. `adj_close` stays as the source gives it.
    """
    columns = {name: frame[column].to_numpy() for column, name in SOURCE_COLUMNS.items()}
    bars = pd.DataFrame({"date": pd.DatetimeIndex(frame.index).date, **columns})
    missing = bars.isna().any(axis=1)
    bars = pd.DataFrame(bars[~missing])

    factor = pd.Series(1.0, index=bars.index)
    for split in splits:
        before = bars["date"] < split.date
        factor[before] = factor[before] * split.ratio
    for column in PRICE_COLUMNS:
        bars[column] = bars[column] * factor
    bars["volume"] = (bars["volume"] / factor).round().astype("int64")
    bars.insert(0, "ticker", ticker)
    return bars, int(missing.sum())


def _write(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    ticker: str,
    bars: pd.DataFrame,
    splits: list[Split],
    *,
    rewrite: bool,
    dropped: dict[str, int],
) -> int:
    """Upsert the bars and splits of one ticker and its `loads` row in one transaction.

    Return the count of new (ticker, date) rows.
    With `rewrite`, delete the stored bars and splits of the ticker first.
    """
    with store.transaction(con):
        con.register("new_bars", bars)
        try:
            added = con.execute(
                "SELECT count(*) FROM new_bars n WHERE NOT EXISTS (SELECT 1 FROM prices p "
                'WHERE p.ticker = n.ticker AND p."date" = CAST(n."date" AS DATE))'
            ).fetchone()
            if rewrite:
                con.execute("DELETE FROM prices WHERE ticker = ?", [ticker])
                con.execute("DELETE FROM splits WHERE ticker = ?", [ticker])
            con.execute(
                'INSERT OR REPLACE INTO prices (ticker, "date", open, high, low, close, adj_close, '
                'volume) SELECT ticker, CAST("date" AS DATE), open, high, low, close, '
                "adj_close, volume FROM new_bars"
            )
        finally:
            con.unregister("new_bars")
        if splits:
            con.executemany(
                'INSERT OR REPLACE INTO splits (ticker, "date", ratio) VALUES (?, ?, ?)',
                [[split.ticker, split.date, split.ratio] for split in splits],
            )
        _write_load(con, client, ticker, _count_bars(con, ticker)[0], dropped)
    return added[0] if added else 0


def _count_bars(
    con: duckdb.DuckDBPyConnection, ticker: str
) -> tuple[int, dt.date | None, dt.date | None]:
    row = con.execute(
        'SELECT count(*), min("date"), max("date") FROM prices WHERE ticker = ?', [ticker]
    ).fetchone()
    return (row[0], row[1], row[2]) if row else (0, None, None)


def _is_fresh(
    con: duckdb.DuckDBPyConnection, client: Client, ticker: str, max_age: dt.timedelta
) -> bool:
    row = con.execute(
        "SELECT loaded_at FROM loads WHERE source = 'prices' AND \"key\" = ?", [ticker]
    ).fetchone()
    return row is not None and row[0] > client.now() - max_age


def _write_load(
    con: duckdb.DuckDBPyConnection,
    client: Client,
    ticker: str,
    rows_total: int,
    dropped: dict[str, int],
) -> None:
    con.execute(
        'INSERT OR REPLACE INTO loads (source, "key", loaded_at, rows_total, dropped) '
        "VALUES ('prices', ?, ?, ?, ?)",
        [ticker, client.now(), rows_total, json.dumps(dropped)],
    )


def get_prices(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    *,
    start: dt.date | None = None,
    end: dt.date | None = None,
    as_of: dt.date | None = None,
) -> pd.DataFrame:
    """Return the stored daily bars in date order.

    The columns are date, open, high, low, close, adj_close and volume. `date` holds
    `datetime.date` values. `start` and `end` are inclusive. A bar is visible when its date
    is on or before `as_of`. Raise `NotLoaded` if the store has no bar for the ticker.

    `adj_close` is the value at download time, adjusted for the dividends known then.
    It is not point in time, so do not use it in a backtest.
    """
    ticker = clean_ticker(ticker)
    if _count_bars(con, ticker)[0] == 0:
        raise NotLoaded("prices", ticker)
    last = min((day for day in (end, as_of) if day is not None), default=dt.date.max)
    frame = con.execute(
        'SELECT "date", open, high, low, close, adj_close, volume FROM prices '
        'WHERE ticker = ? AND "date" BETWEEN ? AND ? ORDER BY "date"',
        [ticker, start or dt.date.min, last],
    ).df()
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    return frame


def get_price(
    con: duckdb.DuckDBPyConnection, ticker: str, *, as_of: dt.date | None = None
) -> PriceBar:
    """Return the last bar on or before `as_of`, or the latest bar if `as_of` is None.

    Raise `NotLoaded` if none exists.
    """
    ticker = clean_ticker(ticker)
    rows = store.fetch_dicts(
        con,
        'SELECT * FROM prices WHERE ticker = ? AND "date" <= ? ORDER BY "date" DESC LIMIT 1',
        [ticker, as_of or dt.date.max],
    )
    if not rows:
        known_before = as_of is not None and _count_bars(con, ticker)[0] > 0
        raise NotLoaded("prices", ticker, as_of if known_before else None)
    return PriceBar.model_validate(rows[0])


def get_splits(con: duckdb.DuckDBPyConnection, ticker: str) -> list[Split]:
    """Return the stored splits in date order."""
    rows = store.fetch_dicts(
        con, 'SELECT * FROM splits WHERE ticker = ? ORDER BY "date"', [clean_ticker(ticker)]
    )
    return [Split.model_validate(row) for row in rows]
