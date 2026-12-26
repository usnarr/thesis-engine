import datetime as dt
import json
from collections.abc import Callable
from typing import Any

import duckdb
import httpx
import pandas as pd
import pytest
import yfinance
from curl_cffi import requests
from rows import read_price_frame
from web import Web

from thesischeck import fetch, prices, store
from thesischeck.companies import NotLoaded
from thesischeck.config import Config

D = dt.date


class Source:
    """Stands in for the download. It returns the next frame and records each call."""

    def __init__(self) -> None:
        self.frames: list[pd.DataFrame] = []
        self.calls: list[tuple[str, dt.date]] = []

    def download(self, symbol: str, start: dt.date) -> pd.DataFrame:
        self.calls.append((symbol, start))
        return self.frames.pop(0)


def read_logs(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return store.fetch_dicts(
        con,
        "SELECT source, host, path, status, size, cache_hit FROM outbound ORDER BY called_at",
        [],
    )


@pytest.fixture
def source(monkeypatch: pytest.MonkeyPatch) -> Source:
    source = Source()
    monkeypatch.setattr(prices, "_download", source.download)
    return source


@pytest.fixture
def log_client(web: Web, cfg: Config, con: duckdb.DuckDBPyConnection) -> fetch.Client:
    return web.connect(cfg, con)


@pytest.fixture
def loaded(
    con: duckdb.DuckDBPyConnection, source: Source, log_client: fetch.Client
) -> duckdb.DuckDBPyConnection:
    source.frames.append(read_price_frame())
    prices.load(con, log_client, ["TEST"])
    return con


Answer = Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]
UNKNOWN = {"code": "Not Found", "description": "No data found, symbol may be delisted"}


def break_network(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    raise requests.exceptions.ConnectionError("connection refused")


def break_bars(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Answer the time zone request, and fail the request for the bars."""
    if "period1" in params:
        return break_network(params)
    meta = {"exchangeTimezoneName": "America/New_York"}
    return 200, {"chart": {"result": [{"meta": meta}], "error": None}}


def answer_one_bar(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    meta = {
        "instrumentType": "EQUITY",
        "exchangeTimezoneName": "America/New_York",
        "currency": "USD",
        "validRanges": ["1d"],
    }
    quote = {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1]}
    bar = {"meta": meta, "timestamp": [1717421400], "indicators": {"quote": [quote]}}
    return 200, {"chart": {"result": [bar], "error": None}}


def answer_unknown(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return 404, {"chart": {"result": None, "error": UNKNOWN}}


def answer_unknown_with_time_zone(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Answer the time zone request, and report no data for the bars."""
    return answer_unknown(params) if "period1" in params else break_bars(params)


@pytest.fixture
def yahoo(monkeypatch: pytest.MonkeyPatch) -> Callable[[Answer], None]:
    """Return a function that answers the HTTP requests of yfinance.

    yfinance has a session singleton, caches on disk and a counter for its time zone fallback.
    The fixture replaces them, so a test neither reads nor leaves state.
    """
    monkeypatch.setattr(yfinance.data.SingletonMeta, "_instances", {})
    monkeypatch.setattr(yfinance.cache._TzCacheManager, "_tz_cache", yfinance.cache._TzCacheDummy())
    monkeypatch.setattr(
        yfinance.cache._CookieCacheManager, "_Cookie_cache", yfinance.cache._CookieCacheDummy()
    )
    monkeypatch.setattr("yfinance.base._tz_info_fetch_ctr", 2)

    def install(answer: Answer) -> None:
        def request(session: object, method: str, url: str, **kwargs: Any) -> requests.Response:
            response = requests.Response()
            response.url = url
            if "/v8/finance/chart/" in url:
                response.status_code, body = answer(kwargs["params"])
                response.content = json.dumps(body).encode()
            return response

        monkeypatch.setattr(requests.Session, "request", request)

    return install


def closes(con: duckdb.DuckDBPyConnection, **kwargs: Any) -> dict[dt.date, float]:
    frame = prices.get_prices(con, "TEST", **kwargs)
    return dict(zip(frame["date"], frame["close"], strict=True))


class TestGetPrices:
    def test_returns_ten_sorted_rows_with_seven_columns_when_ticker_is_loaded(self, loaded):
        frame = prices.get_prices(loaded, "TEST")

        assert list(frame.columns) == [
            "date",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume",
        ]
        assert len(frame) == 10
        assert list(frame["date"]) == sorted(frame["date"])
        assert frame["date"].iloc[0] == D(2024, 6, 3)

    def test_scales_close_by_split_ratio_when_bar_is_before_split(self, loaded):
        week = closes(loaded, end=D(2024, 6, 7))

        assert list(week.values()) == pytest.approx([200, 202, 204, 206, 208])

    def test_keeps_source_close_when_bar_is_on_or_after_split(self, loaded):
        week = closes(loaded, start=D(2024, 6, 10))

        assert list(week.values()) == pytest.approx([105, 106, 107, 108, 109])

    def test_scales_open_high_low_like_close_when_bar_is_before_split(self, loaded):
        bar = prices.get_price(loaded, "TEST", as_of=D(2024, 6, 7))

        assert (bar.open, bar.high, bar.low) == pytest.approx((207, 209, 206))

    def test_divides_volume_by_split_ratio_when_bar_is_before_split(self, loaded):
        frame = prices.get_prices(loaded, "TEST").set_index("date")

        assert frame.loc[D(2024, 6, 7), "volume"] == 500
        assert frame.loc[D(2024, 6, 10), "volume"] == 1000

    def test_keeps_source_adj_close_when_rows_span_split(self, loaded):
        frame = prices.get_prices(loaded, "TEST")

        assert list(frame["adj_close"]) == pytest.approx([100 + i for i in range(10)])

    def test_hides_later_bars_when_as_of_is_before_them(self, loaded):
        frame = prices.get_prices(loaded, "TEST", as_of=D(2024, 6, 7))

        assert len(frame) == 5
        assert list(frame["date"])[-1] == D(2024, 6, 7)
        assert frame["close"].iloc[-1] == pytest.approx(208)

    def test_includes_both_ends_when_start_and_end_are_given(self, loaded):
        frame = prices.get_prices(loaded, "TEST", start=D(2024, 6, 10), end=D(2024, 6, 12))

        assert list(frame["date"]) == [D(2024, 6, 10), D(2024, 6, 11), D(2024, 6, 12)]

    def test_uses_earlier_bound_when_end_and_as_of_differ(self, loaded):
        frame = prices.get_prices(loaded, "TEST", end=D(2024, 6, 12), as_of=D(2024, 6, 11))

        assert list(frame["date"])[-1] == D(2024, 6, 11)

    def test_returns_empty_frame_when_as_of_is_before_first_bar(self, loaded):
        frame = prices.get_prices(loaded, "TEST", as_of=D(2024, 6, 2))

        assert frame.empty
        assert "close" in frame.columns

    def test_raises_not_loaded_when_ticker_has_no_bars(self, loaded):
        with pytest.raises(NotLoaded) as error:
            prices.get_prices(loaded, "NONE")

        assert (error.value.source, error.value.key) == ("prices", "NONE")

    def test_reads_same_bars_when_ticker_is_lower_case(self, loaded):
        assert len(prices.get_prices(loaded, "test")) == 10


class TestGetPrice:
    def test_returns_friday_bar_when_as_of_is_saturday(self, loaded):
        bar = prices.get_price(loaded, "TEST", as_of=D(2024, 6, 8))

        assert bar.date == D(2024, 6, 7)
        assert bar.close == pytest.approx(208)
        assert bar.bar_id == "price:TEST:2024-06-07"

    def test_returns_latest_bar_when_as_of_is_none(self, loaded):
        assert prices.get_price(loaded, "TEST").date == D(2024, 6, 14)

    def test_raises_not_loaded_when_as_of_is_before_first_bar(self, loaded):
        with pytest.raises(NotLoaded, match="nothing known on or before 2024-06-02"):
            prices.get_price(loaded, "TEST", as_of=D(2024, 6, 2))

    def test_raises_not_loaded_when_ticker_has_no_bars(self, con):
        with pytest.raises(NotLoaded):
            prices.get_price(con, "NONE")


class TestSplits:
    def test_returns_one_split_when_fixture_has_one(self, loaded):
        assert prices.get_splits(loaded, "TEST") == [
            prices.Split(ticker="TEST", date=D(2024, 6, 10), ratio=2.0)
        ]

    def test_returns_empty_list_when_ticker_has_no_splits(self, con):
        assert prices.get_splits(con, "NONE") == []

    def test_multiplies_ratios_when_second_split_follows(self, loaded, source, log_client):
        frame = read_price_frame()
        frame.loc[frame.index[8], "Stock Splits"] = 3.0
        source.frames.append(frame)

        [result] = prices.load(loaded, log_client, ["TEST"])
        week = closes(loaded)

        assert week[D(2024, 6, 3)] == pytest.approx(600)
        assert week[D(2024, 6, 10)] == pytest.approx(315)
        assert week[D(2024, 6, 13)] == pytest.approx(108)
        assert [split.ratio for split in prices.get_splits(loaded, "TEST")] == [2.0, 3.0]
        assert (result.rows_added, result.rows_total) == (0, 10)

    def test_rewrites_all_bars_when_new_split_appears(self, loaded, source, log_client):
        frame = read_price_frame().iloc[:8].copy()
        frame["Stock Splits"] = 0.0
        frame.loc[frame.index[7], "Stock Splits"] = 4.0
        source.frames.append(frame)

        prices.load(loaded, log_client, ["TEST"])
        stored = prices.get_prices(loaded, "TEST")

        assert list(stored["date"]) == list(pd.DatetimeIndex(frame.index).date)
        assert prices.get_splits(loaded, "TEST") == [
            prices.Split(ticker="TEST", date=D(2024, 6, 12), ratio=4.0)
        ]

    def test_upserts_without_delete_when_no_new_split_appears(self, loaded, source, log_client):
        frame = read_price_frame().iloc[5:].copy()
        frame["Close"] = frame["Close"] + 1
        source.frames.append(frame)

        [result] = prices.load(loaded, log_client, ["TEST"])
        week = closes(loaded)

        assert result.rows_total == 10
        assert week[D(2024, 6, 7)] == pytest.approx(208)
        assert week[D(2024, 6, 10)] == pytest.approx(106)


class TestLoad:
    def test_adds_ten_rows_when_store_is_empty(self, con, source, log_client):
        source.frames.append(read_price_frame())

        [result] = prices.load(con, log_client, ["TEST"])

        assert result.model_dump() == {
            "source": "prices",
            "key": "TEST",
            "skipped": False,
            "rows_added": 10,
            "rows_total": 10,
            "dropped": {},
            "latest_known_at": D(2024, 6, 14),
            "warnings": [],
        }

    def test_adds_zero_rows_when_loaded_twice(self, loaded, source, log_client):
        source.frames.append(read_price_frame())

        [result] = prices.load(loaded, log_client, ["TEST"])

        assert (result.rows_added, result.rows_total) == (0, 10)

    def test_drops_and_counts_row_when_frame_holds_nan_row(self, con, source, log_client):
        frame = read_price_frame()
        frame.loc[frame.index[2], ["Open", "High", "Low", "Close", "Adj Close"]] = float("nan")
        source.frames.append(frame)

        [result] = prices.load(con, log_client, ["TEST"])

        assert result.dropped == {"missing": 1}
        assert result.rows_total == 9
        assert D(2024, 6, 5) not in set(prices.get_prices(con, "TEST")["date"])

    def test_logs_one_yfinance_call_when_loading_one_ticker(self, con, source, log_client):
        source.frames.append(read_price_frame())

        prices.load(con, log_client, ["TEST"])

        assert read_logs(con) == [
            {
                "source": "yfinance",
                "host": "query2.finance.yahoo.com",
                "path": "/v8/finance/chart/TEST",
                "status": 200,
                "size": 0,
                "cache_hit": False,
            }
        ]

    def test_logs_call_and_returns_error_when_download_raises(self, con, monkeypatch, log_client):
        def fail(symbol: str, start: dt.date) -> pd.DataFrame:
            raise RuntimeError("source down")

        monkeypatch.setattr(prices, "_download", fail)

        [result] = prices.load(con, log_client, ["TEST"])

        assert (result.rows_added, result.warnings) == (0, ["error:download_error"])
        assert [row["status"] for row in read_logs(con)] == [0]
        assert con.execute("SELECT count(*) FROM loads").fetchone() == (0,)

    def test_returns_error_and_loads_next_ticker_when_first_download_fails(
        self, con, monkeypatch, log_client
    ):
        def download(symbol: str, start: dt.date) -> pd.DataFrame:
            if symbol == "TEST":
                raise ValueError("no such symbol")
            return read_price_frame()

        monkeypatch.setattr(prices, "_download", download)

        broken, loaded = prices.load(con, log_client, ["TEST", "OTHER"])

        assert (broken.rows_added, broken.warnings) == (0, ["error:download_error"])
        assert (loaded.rows_added, loaded.warnings) == (10, [])

    @pytest.mark.parametrize("answer", [break_network, break_bars])
    def test_returns_download_error_when_network_of_yfinance_fails(
        self, con, yahoo, log_client, answer: Answer
    ):
        yahoo(answer)

        [result] = prices.load(con, log_client, ["TEST"])

        assert result.warnings == ["error:download_error"]

    def test_returns_download_error_when_only_the_time_zone_request_fails(
        self, con, yahoo, log_client
    ):
        answers = iter([break_network, answer_one_bar])
        yahoo(lambda params: next(answers)(params))

        [result] = prices.load(con, log_client, ["TEST"])

        assert result.warnings == ["error:download_error"]
        assert list(answers) == []

    @pytest.mark.parametrize("answer", [answer_unknown, answer_unknown_with_time_zone])
    def test_warns_no_data_when_yahoo_does_not_know_the_symbol(
        self, con, yahoo, log_client, answer: Answer
    ):
        yahoo(answer)

        [result] = prices.load(con, log_client, ["NOSUCH"])

        assert result.warnings == ["no_data"]

    def test_returns_offline_miss_without_download_when_client_is_offline(
        self, con, source, cfg: Config
    ):
        source.frames.append(read_price_frame())
        offline = fetch.connect(
            cfg, con, transport=httpx.MockTransport(lambda r: httpx.Response(404))
        )

        [result] = prices.load(con, offline, ["TEST"])

        assert result.warnings == ["error:offline_miss"]
        assert source.calls == []
        assert read_logs(con) == []

    def test_waits_for_rate_limit_when_loading_two_tickers(
        self, con, source, web: Web, cfg: Config
    ):
        source.frames += [read_price_frame(), read_price_frame()]
        slow = cfg.model_copy(update={"fetch": cfg.fetch.model_copy(update={"rate_per_s": 0.5})})

        prices.load(con, web.connect(slow, con), ["TEST", "OTHER"])

        assert web.t == 2.0

    def test_strips_and_upper_cases_ticker_when_ticker_has_spaces(self, con, source, log_client):
        source.frames.append(read_price_frame())

        [result] = prices.load(con, log_client, [" test "])

        assert result.key == "TEST"
        assert source.calls[0][0] == "TEST"
        assert len(prices.get_prices(con, " test ")) == 10
        assert prices.get_price(con, " test ").ticker == "TEST"
        assert len(prices.get_splits(con, " test ")) == 1

    def test_warns_and_writes_nothing_when_frame_is_empty(self, con, source, log_client):
        source.frames.append(read_price_frame().iloc[:0])

        [result] = prices.load(con, log_client, ["TEST"])

        assert (result.rows_added, result.warnings) == (0, ["no_data"])
        assert con.execute("SELECT count(*) FROM loads").fetchone() == (0,)

    def test_starts_download_at_config_default_when_start_is_none(self, con, source, log_client):
        source.frames.append(read_price_frame())

        prices.load(con, log_client, ["test"])

        assert source.calls == [("TEST", D(2010, 1, 1))]

    def test_starts_download_at_client_config_start_when_start_is_none(
        self, con, source, web: Web, cfg: Config
    ):
        source.frames.append(read_price_frame())
        later = cfg.model_copy(
            update={"prices": cfg.prices.model_copy(update={"start": D(2020, 1, 2)})}
        )

        prices.load(con, web.connect(later, con), ["TEST"])

        assert source.calls == [("TEST", D(2020, 1, 2))]

    def test_starts_download_at_oldest_bar_when_store_is_older(self, loaded, source, log_client):
        source.frames.append(read_price_frame())

        prices.load(loaded, log_client, ["TEST"], start=D(2024, 6, 12))

        assert source.calls[-1] == ("TEST", D(2024, 6, 3))

    def test_writes_loads_row_when_load_succeeds(self, loaded):
        row = loaded.execute(
            "SELECT rows_total, dropped FROM loads WHERE source = 'prices' AND \"key\" = 'TEST'"
        ).fetchone()

        assert row is not None
        assert (row[0], json.loads(row[1])) == (10, {})

    def test_skips_download_when_load_is_fresher_than_max_age(self, loaded, source, log_client):
        [result] = prices.load(loaded, log_client, ["TEST"], max_age=dt.timedelta(days=1))

        assert result.skipped is True
        assert (result.rows_added, result.rows_total) == (0, 10)
        assert len(source.calls) == 1
        assert len(read_logs(loaded)) == 1

    def test_downloads_when_load_is_older_than_max_age(self, loaded, source, log_client):
        loaded.execute("UPDATE loads SET loaded_at = loaded_at - INTERVAL 2 DAY")
        source.frames.append(read_price_frame())

        [result] = prices.load(loaded, log_client, ["TEST"], max_age=dt.timedelta(days=1))

        assert result.skipped is False
        assert len(source.calls) == 2

    def test_returns_one_result_per_ticker_when_loading_two(self, con, source, log_client):
        source.frames += [read_price_frame(), read_price_frame()]

        results = prices.load(con, log_client, ["TEST", "OTHER"])

        assert [result.key for result in results] == ["TEST", "OTHER"]
        assert len(prices.get_prices(con, "OTHER")) == 10
