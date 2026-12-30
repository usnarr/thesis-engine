import datetime as dt
import json
import time

import duckdb
import httpx
import pytest
from rows import read_fred_series
from web import Web

from thesischeck import macro
from thesischeck.companies import LoadResult, NotLoaded
from thesischeck.config import Config, ConfigError, Fred, FredSeries
from thesischeck.fetch import Client

FAKE_VALUE = "fake-secret-1234"
SECRET_ENV = "TEST_FRED_SECRET"


@pytest.fixture
def fred_cfg(config: Config) -> Config:
    fred = Fred(
        api_key_env=SECRET_ENV,
        lag_days=1,
        series={
            "us10y": FredSeries(id="DGS10", scale=0.01),
            "vix": FredSeries(id="VIXCLS", scale=1),
        },
    )
    return config.model_copy(update={"fred": fred})


@pytest.fixture
def fake(
    fred_cfg: Config, con: duckdb.DuckDBPyConnection, web: Web, monkeypatch: pytest.MonkeyPatch
) -> Client:
    monkeypatch.setenv(SECRET_ENV, FAKE_VALUE)
    web.pages[macro.FRED_URL] = read_fred_series
    return web.connect(fred_cfg, con)


def run_load(
    con: duckdb.DuckDBPyConnection,
    fake: Client,
    names: list[str] | None,
    max_age: dt.timedelta | None = None,
) -> list[LoadResult]:
    return macro.load(con, fake, names, max_age=max_age)


def test_load_adds_three_rows_and_counts_one_missing_when_series_has_a_dot(
    con: duckdb.DuckDBPyConnection, fake: Client
):
    [result] = run_load(con, fake, ["us10y"])
    assert result.source == "macro"
    assert result.key == "us10y"
    assert result.rows_added == 3
    assert result.rows_total == 3
    assert result.dropped == {"missing": 1}
    assert result.skipped is False


def test_stored_value_is_scaled_when_series_has_a_scale(
    con: duckdb.DuckDBPyConnection, fake: Client
):
    run_load(con, fake, ["us10y"])
    row = con.execute("SELECT value FROM macro WHERE date = '2024-06-03'").fetchone()
    assert row is not None
    assert row[0] == pytest.approx(0.0441)


def test_known_at_is_date_plus_lag_when_lag_days_is_one(
    con: duckdb.DuckDBPyConnection, fake: Client
):
    run_load(con, fake, ["us10y"])
    row = con.execute("SELECT known_at FROM macro WHERE date = '2024-06-04'").fetchone()
    assert row is not None
    assert row[0] == dt.date(2024, 6, 5)


def test_get_value_skips_unknown_row_when_as_of_is_before_known_at(
    con: duckdb.DuckDBPyConnection, fake: Client
):
    run_load(con, fake, ["us10y"])
    point = macro.get_value(con, "us10y", as_of=dt.date(2024, 6, 4))
    assert point.value == pytest.approx(0.0441)
    assert point.point_id == "macro:us10y:2024-06-03"


def test_get_value_returns_next_row_when_as_of_reaches_known_at(
    con: duckdb.DuckDBPyConnection, fake: Client
):
    run_load(con, fake, ["us10y"])
    point = macro.get_value(con, "us10y", as_of=dt.date(2024, 6, 5))
    assert point.value == pytest.approx(0.0433)


def test_get_series_returns_two_rows_when_as_of_is_june_sixth(
    con: duckdb.DuckDBPyConnection, fake: Client
):
    run_load(con, fake, ["us10y"])
    frame = macro.get_series(con, "us10y", as_of=dt.date(2024, 6, 6))
    assert list(frame.columns) == ["date", "value", "known_at"]
    assert len(frame) == 2


def test_get_series_bounds_are_inclusive_when_start_and_end_are_given(
    con: duckdb.DuckDBPyConnection, fake: Client
):
    run_load(con, fake, ["us10y"])
    frame = macro.get_series(con, "us10y", start=dt.date(2024, 6, 4), end=dt.date(2024, 6, 6))
    assert list(frame["date"]) == [dt.date(2024, 6, 4), dt.date(2024, 6, 6)]


def test_index_level_is_unscaled_when_scale_is_one(con: duckdb.DuckDBPyConnection, fake: Client):
    run_load(con, fake, ["vix"])
    assert macro.get_value(con, "vix").value == 13.11


def test_load_raises_config_error_naming_field_without_value_when_variable_is_unset(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv(SECRET_ENV)
    with pytest.raises(ConfigError, match=r"fred\.api_key_env") as caught:
        run_load(con, fake, ["us10y"])
    assert SECRET_ENV not in str(caught.value)
    assert web.requests == []


def test_sends_key_but_keeps_it_out_of_log_and_cache_when_load_runs(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    run_load(con, fake, ["us10y"])

    [request] = web.requests
    assert request.url.params["api_key"] == FAKE_VALUE
    assert request.url.host == "api.stlouisfed.org"
    outbound = con.execute("SELECT * FROM outbound").fetchall()
    assert [(row[1], row[3]) for row in outbound] == [("fred", "/fred/series/observations")]
    assert FAKE_VALUE not in repr(outbound)
    cached = [path for path in fake.cfg.cache_path.rglob("*") if path.is_file()]
    [meta] = [path for path in cached if path.suffix == ".json"]
    assert json.loads(meta.read_text())["url"] == f"{macro.FRED_URL}?series_id=DGS10&file_type=json"
    assert all(FAKE_VALUE.encode() not in path.read_bytes() for path in cached)


def test_get_value_raises_not_loaded_when_name_has_no_data(con: duckdb.DuckDBPyConnection):
    with pytest.raises(NotLoaded):
        macro.get_value(con, "nope")


def test_load_raises_config_error_naming_series_when_name_is_not_mapped(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    with pytest.raises(ConfigError, match="nope"):
        run_load(con, fake, ["nope"])
    assert web.requests == []


def test_load_reads_every_configured_series_when_names_is_none(
    con: duckdb.DuckDBPyConnection, fake: Client
):
    results = run_load(con, fake, None)
    assert [r.key for r in results] == ["us10y", "vix"]


def test_load_adds_no_rows_when_run_twice(con: duckdb.DuckDBPyConnection, fake: Client):
    run_load(con, fake, ["us10y"])
    [second] = run_load(con, fake, ["us10y"])
    assert second.rows_added == 0
    assert second.rows_total == 3


def test_load_skips_fetch_when_data_is_fresher_than_max_age(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    run_load(con, fake, ["us10y"])
    [second] = run_load(con, fake, ["us10y"], max_age=dt.timedelta(days=1))
    assert second.skipped is True
    assert second.rows_total == 3
    assert second.latest_known_at == dt.date(2024, 6, 7)
    assert len(web.requests) == 1


def add_observation(request: httpx.Request) -> bytes:
    body = json.loads(read_fred_series(request))
    body["observations"].append({"date": "2024-06-10", "value": "4.50"})
    return json.dumps(body).encode()


def test_load_fetches_again_when_page_changes_and_load_has_no_max_age(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    run_load(con, fake, ["us10y"])
    web.pages[macro.FRED_URL] = add_observation
    web.pass_days(30)

    [second] = run_load(con, fake, ["us10y"])

    assert len(web.requests) == 2
    assert second.rows_added == 1
    assert second.rows_total == 4


def test_load_fetches_again_when_stored_load_is_older_than_max_age(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    run_load(con, fake, ["us10y"], max_age=dt.timedelta(days=1))
    web.pages[macro.FRED_URL] = add_observation
    web.pass_days(2)

    [second] = run_load(con, fake, ["us10y"], max_age=dt.timedelta(days=1))

    assert second.skipped is False
    assert second.rows_added == 1
    assert len(web.requests) == 2


def test_load_fetches_again_when_cached_response_is_older_than_max_age(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    run_load(con, fake, ["us10y"])
    web.pass_days(0.5)
    run_load(con, fake, ["us10y"])
    assert len(web.requests) == 1
    web.pass_days(0.75)

    [third] = run_load(con, fake, ["us10y"], max_age=dt.timedelta(days=1))

    assert third.skipped is False
    assert len(web.requests) == 2


def map_ten_year(web: Web, cfg: Config, con: duckdb.DuckDBPyConnection, series_id: str) -> Client:
    fred = cfg.fred.model_copy(update={"series": {"us10y": FredSeries(id=series_id, scale=1)}})
    return web.connect(cfg.model_copy(update={"fred": fred}), con)


def test_load_replaces_rows_when_series_id_changes_within_max_age(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    web.pages[macro.FRED_URL] = add_observation
    run_load(con, fake, ["us10y"])
    web.pages[macro.FRED_URL] = read_fred_series
    changed = map_ten_year(web, fake.cfg, con, "VIXCLS")

    [result] = run_load(con, changed, ["us10y"], max_age=dt.timedelta(days=1))

    assert result.skipped is False
    assert result.rows_added == result.rows_total
    assert con.execute("SELECT DISTINCT series_id FROM macro").fetchall() == [("VIXCLS",)]


def test_load_fetches_again_when_series_id_changes_after_an_empty_load(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    web.pages[macro.FRED_URL] = b'{"observations": []}'
    run_load(con, fake, ["us10y"])
    web.pages[macro.FRED_URL] = read_fred_series
    changed = map_ten_year(web, fake.cfg, con, "VIXCLS")

    [result] = run_load(con, changed, ["us10y"], max_age=dt.timedelta(days=1))

    assert result.skipped is False
    assert result.rows_added > 0


def make_observations(days: list[dt.date]) -> bytes:
    items = [{"date": day.isoformat(), "value": str(i)} for i, day in enumerate(days)]
    return json.dumps({"observations": items}).encode()


def test_load_takes_under_three_seconds_when_series_has_4000_points(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    days = [dt.date(2010, 1, 1) + dt.timedelta(days=i) for i in range(4000)]
    web.pages[macro.FRED_URL] = make_observations(days)

    started = time.perf_counter()
    [result] = run_load(con, fake, ["vix"])

    assert time.perf_counter() - started < 3
    assert result.rows_added == 4000


def test_load_keeps_the_last_value_when_a_date_repeats(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    web.pages[macro.FRED_URL] = make_observations([dt.date(2024, 6, 3), dt.date(2024, 6, 3)])

    [result] = run_load(con, fake, ["vix"])

    assert result.rows_total == 1
    assert macro.get_value(con, "vix").value == 1


def fail_ten_year(request: httpx.Request) -> bytes | httpx.Response:
    if request.url.params["series_id"] == "DGS10":
        return httpx.Response(404)
    return read_fred_series(request)


def test_load_returns_error_and_loads_next_series_when_first_series_is_not_found(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web
):
    web.pages[macro.FRED_URL] = fail_ten_year

    failed, loaded = run_load(con, fake, ["us10y", "vix"])

    assert (failed.key, failed.rows_added, failed.warnings) == ("us10y", 0, ["error:not_found"])
    assert loaded.key == "vix"
    assert loaded.rows_added > 0
    assert loaded.warnings == []


@pytest.mark.parametrize(
    "body",
    [b'{"error_message": "Bad Request"}', b"[" * 200_000 + b"]" * 200_000],
    ids=["no list", "deep JSON"],
)
def test_load_returns_bad_body_and_caches_nothing_when_body_has_no_observations(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web, body: bytes
):
    web.pages[macro.FRED_URL] = body

    [result] = run_load(con, fake, ["us10y"])
    run_load(con, fake, ["us10y"])

    assert result.warnings == ["error:bad_body"]
    assert len(web.requests) == 2


@pytest.mark.parametrize(
    "item",
    [
        {"date": "2024-06-03", "value": None},
        {"value": "4.41"},
        {"date": None, "value": "4.41"},
        {"date": "2024-06-03", "value": "NaN"},
        {"date": "2024-06-03", "value": "inf"},
        {"date": "2024-06-03", "value": 10**400},
        "not an object",
    ],
)
def test_parse_counts_item_as_missing_when_item_is_unusable(item: object):
    body = json.dumps({"observations": [item, {"date": "2024-06-04", "value": "4.0"}]})

    rows, missing = macro.parse_observations(body.encode(), 1, dt.timedelta(0))

    assert missing == 1
    assert [row[0] for row in rows] == [dt.date(2024, 6, 4)]


def test_parse_counts_item_as_missing_when_its_known_date_is_after_the_last_date():
    items = [{"date": "9999-12-31", "value": "1"}, {"date": "2024-06-04", "value": "4.0"}]
    body = json.dumps({"observations": items})

    rows, missing = macro.parse_observations(body.encode(), 1, dt.timedelta(days=1))

    assert missing == 1
    assert [row[2] for row in rows] == [dt.date(2024, 6, 5)]


@pytest.mark.parametrize("body", [b"{}", b'{"observations": null}', b"[]", b"not json"])
def test_parse_raises_value_error_when_body_has_no_observation_list(body: bytes):
    with pytest.raises(ValueError, match="observation"):
        macro.parse_observations(body, 1, dt.timedelta(0))


def test_get_series_returns_empty_frame_when_range_of_loaded_series_has_no_points(
    con: duckdb.DuckDBPyConnection, fake: Client
):
    run_load(con, fake, ["us10y"])

    frame = macro.get_series(con, "us10y", start=dt.date(2030, 1, 1))

    assert frame.empty
    assert list(frame.columns) == ["date", "value", "known_at"]


def test_get_value_says_nothing_is_known_when_as_of_is_before_first_point(
    con: duckdb.DuckDBPyConnection, fake: Client
):
    run_load(con, fake, ["us10y"])

    with pytest.raises(NotLoaded, match="nothing known on or before 2020-01-01"):
        macro.get_value(con, "us10y", as_of=dt.date(2020, 1, 1))
