import datetime as dt
from pathlib import Path

import duckdb
import pytest
from rows import read_fred_series
from web import Web

from thesischeck import macro
from thesischeck.companies import LoadResult, NotLoaded
from thesischeck.config import Config, ConfigError, Fred, FredSeries
from thesischeck.fetch import Client

FIXTURES = Path(__file__).parent / "fixtures" / "fred"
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


def test_load_raises_config_error_naming_variable_when_variable_is_unset(
    con: duckdb.DuckDBPyConnection, fake: Client, web: Web, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv(SECRET_ENV)
    with pytest.raises(ConfigError, match=SECRET_ENV):
        run_load(con, fake, ["us10y"])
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
    assert cached
    assert all(FAKE_VALUE not in path.name for path in cached)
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
