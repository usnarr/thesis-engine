import dataclasses
import datetime as dt
import itertools
import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import duckdb
import evals.fundamentals as fundamentals
import pandas as pd
import pytest
from evals.fundamentals import golden
from rows import CIK, TEST_LINES, make_document, make_sec_list, make_submissions

from thesischeck import evals as thesis_evals
from thesischeck import facts, macro, prices, store, tagmap
from thesischeck.config import Config, Models
from thesischeck.fetch import Client

SYNTHETIC_EXPECTED = """
ticker = "TEST"

[[filings]]
accession = "0000000000-25-000001"
form = "10-K"
filed = 2025-03-10
period_end = 2025-01-31

[[filings]]
accession = "0000000000-24-000004"
form = "10-Q"
filed = 2024-11-20
period_end = 2024-10-31

[[lines]]
accession = "0000000000-25-000001"
metric = "revenue"
label = "Revenue"
freq = "annual"
period_end = 2025-01-31
value = 500

[[lines]]
accession = "0000000000-25-000001"
metric = "net_income"
label = "Net income"
freq = "annual"
period_end = 2025-01-31
value = 100

[[lines]]
accession = "0000000000-25-000001"
metric = "cfo"
label = "Net cash provided by operating activities"
freq = "annual"
period_end = 2025-01-31
value = 180

[[lines]]
accession = "0000000000-25-000001"
metric = "eps_diluted"
label = "Diluted"
freq = "annual"
period_end = 2025-01-31
value = 9.71
decimals = 2

[[lines]]
accession = "0000000000-25-000001"
metric = "gross_profit"
label = "No gross profit line"
freq = "annual"
period_end = 2025-01-31
absent = true
coverage = "missing"

[[lines]]
accession = "0000000000-24-000004"
metric = "revenue"
label = "Revenue, three months"
freq = "quarter"
period_end = 2024-10-31
value = 130

[[lines]]
accession = "0000000000-24-000004"
metric = "revenue"
label = "Revenue, nine months"
freq = "ytd"
period_end = 2024-10-31
value = 350

[[lines]]
accession = "0000000000-24-000004"
metric = "cfo"
label = "Net cash provided by operating activities, nine months"
freq = "ytd"
period_end = 2024-10-31
value = 120

[[lines]]
accession = "0000000000-24-000004"
metric = "eps_diluted"
label = "Diluted, three months"
freq = "quarter"
period_end = 2024-10-31
value = 2.60
decimals = 2

[[lines]]
accession = "0000000000-24-000004"
metric = "shares_diluted"
label = "Diluted shares, three months"
freq = "quarter"
period_end = 2024-10-31
value = 10.4
decimals = 1
"""
RECORDED_TICKERS = golden.list_tickers()
NOT_RECORDED = "no golden EDGAR files are recorded. Run tests/golden/record.py --edgar."
SOURCES = [
    "synthetic",
    pytest.param("recorded", marks=pytest.mark.skipif(not RECORDED_TICKERS, reason=NOT_RECORDED)),
]
PRICE_FILES = golden.list_price_files()
SPLIT_FILES = [
    path
    for path in PRICE_FILES
    if (golden.read_price_frame(path)["Stock Splits"].to_numpy() > 0).any()
]
FRED_FILES = sorted((golden.GOLDEN_DIR / "fred").glob("*.json"))
FAKE_KEY = "fake-test-value"
SUM_TOLERANCE = 0.005


@dataclasses.dataclass
class Replay:
    root: Path
    tickers: list[str]
    con: duckdb.DuckDBPyConnection
    client: Client
    loads: list[facts.LoadResult]


def make_config(folder: Path) -> Config:
    fake = {role: f"fake/{role}" for role in Models.model_fields}
    return Config(
        store_path=folder / "store.duckdb", cache_path=folder / "cache", models=Models(**fake)
    )


def write_synthetic(root: Path) -> Path:
    """Write a golden directory for the test company TEST, in the recorded layout."""
    edgar_dir = root / "edgar"
    edgar_dir.mkdir(parents=True)
    (edgar_dir / "company_tickers.json").write_bytes(make_sec_list([("TEST", CIK, "Test Corp")]))
    (edgar_dir / f"CIK{CIK}.json").write_text(json.dumps(make_document(TEST_LINES)))
    (edgar_dir / f"submissions_CIK{CIK}.json").write_bytes(make_submissions(CIK))
    (root / "expected").mkdir()
    (root / "expected" / "TEST.toml").write_text(SYNTHETIC_EXPECTED, encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_synthetic(tmp_path_factory.mktemp("golden"))


@pytest.fixture(scope="module", params=SOURCES)
def replay(
    request: pytest.FixtureRequest,
    synthetic_root: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Replay]:
    root = synthetic_root if request.param == "synthetic" else golden.GOLDEN_DIR
    tickers = golden.list_tickers(root)
    folder = tmp_path_factory.mktemp(request.param)
    cfg = make_config(folder)
    con = store.connect(cfg.store_path)
    client = golden.connect(cfg, root, cfg.cache_path)
    try:
        yield Replay(root, tickers, con, client, golden.load(con, client, tickers))
    finally:
        client.close()
        con.close()


def list_flows() -> list[str]:
    return [name for name, entry in tagmap.load_map().items() if entry.kind == "flow"]


def is_close(total: float, target: float) -> bool:
    return abs(total - target) <= max(abs(target) * SUM_TOLERANCE, 0.5)


def find_latest_10k(con: duckdb.DuckDBPyConnection, ticker: str) -> facts.Fact:
    filed = [f for f in facts.get_facts(con, ticker, vintages=True) if f.form == "10-K"]
    return max(filed, key=lambda f: f.known_at)


class TestLines:
    def test_matches_each_expected_line_when_reading_at_filing_date(self, replay: Replay):
        expected = golden.list_expected(replay.root)

        outcomes = [o for e in expected for o in golden.check_ticker(replay.con, e)]

        assert {e.ticker for e in expected} <= set(replay.tickers)
        assert outcomes
        assert [o for o in outcomes if o.status != "matched"] == []

    def test_returns_none_and_coverage_when_line_is_absent(self, replay: Replay):
        checked = [
            golden.check_line(replay.con, e, line)
            for e in golden.list_expected(replay.root)
            for line in e.lines
            if line.absent
        ]

        assert checked
        assert all(o.actual is None and o.status == "matched" for o in checked), checked


class TestPointInTime:
    def test_holds_no_later_fact_when_reading_at_each_known_at(self, replay: Replay):
        for ticker in replay.tickers:
            days = sorted({f.known_at for f in facts.get_facts(replay.con, ticker, vintages=True)})
            for day in days:
                rows = facts.get_facts(replay.con, ticker, as_of=day, vintages=True)

                assert max(f.known_at for f in rows) <= day, (ticker, day)

    def test_ends_annual_series_a_year_earlier_when_day_before_latest_10k(self, replay: Replay):
        for ticker in replay.tickers:
            latest = find_latest_10k(replay.con, ticker)
            before = latest.known_at - dt.timedelta(days=1)
            full = facts.get_series(replay.con, ticker, "revenue", freq="annual")
            cut = facts.get_series(replay.con, ticker, "revenue", freq="annual", as_of=before)

            assert full[-1].fiscal_year is not None, ticker
            assert cut[-1].fiscal_year == full[-1].fiscal_year - 1, ticker
            for metric in list_flows():
                value = facts.ttm(replay.con, ticker, metric, as_of=before)
                accessions = {
                    f.accession for i in value.ids if (f := facts.get_fact(replay.con, i))
                }

                assert latest.accession not in accessions, (ticker, metric)
                assert value.known_at is None or value.known_at < latest.known_at


class TestIdentities:
    def test_sums_quarters_to_fiscal_year_when_year_is_complete(self, replay: Replay):
        checked = 0
        for ticker in replay.tickers:
            quarters = facts.get_quarters(replay.con, ticker, list_flows())
            for metric in list_flows():
                for year in facts.get_series(replay.con, ticker, metric, freq="annual"):
                    group = [q for q in quarters[metric] if q.fiscal_year == year.fiscal_year]
                    values = [q.value for q in group if q.value is not None]
                    if year.value is None or len(values) != 4:
                        continue
                    checked += 1
                    flagged = all("quarters_do_not_sum" in q.warnings for q in group)

                    assert flagged or is_close(sum(values), year.value), (ticker, metric, year)

        assert checked

    def test_equals_fiscal_year_when_ttm_ends_at_year_end(self, replay: Replay):
        checked = 0
        for ticker in replay.tickers:
            for metric in list_flows():
                rolling = facts.get_series(replay.con, ticker, metric, freq="ttm")
                for year in facts.get_series(replay.con, ticker, metric, freq="annual"):
                    found = golden.find_value(rolling, year.period_end)
                    if year.value is None or found is None or found.value is None:
                        continue
                    checked += 1
                    flagged = "quarters_do_not_sum" in found.warnings

                    assert flagged or is_close(found.value, year.value), (ticker, metric, year)

        assert checked

    def test_spaces_quarter_ends_80_to_120_days_when_reading_grid(self, replay: Replay):
        for ticker in replay.tickers:
            grid = facts.get_quarters(replay.con, ticker)
            lengths = {len(values) for values in grid.values()}
            ends = [v.period_end for v in grid["revenue"]]
            gaps = [(later - earlier).days for earlier, later in itertools.pairwise(ends)]

            assert len(lengths) == 1, ticker
            assert all(80 <= gap <= 120 for gap in gaps), (ticker, gaps)
            for values in grid.values():
                assert [v.period_end for v in values] == ends, ticker


class TestReload:
    def test_adds_no_rows_when_loading_golden_files_again(self, replay: Replay):
        first = {r.key: r.rows_total for r in replay.loads}

        again = facts.load(replay.con, replay.client, replay.tickers)

        assert all(r.rows_total > 0 for r in replay.loads)
        assert [r.rows_added for r in again] == [0] * len(replay.tickers)
        assert {r.key: r.rows_total for r in again} == first


class TestReplay:
    def test_raises_replay_miss_when_no_golden_file_answers(
        self, tmp_path: Path, con: duckdb.DuckDBPyConnection, cfg: Config
    ):
        with (
            golden.connect(cfg, tmp_path, tmp_path / "replay") as client,
            pytest.raises(golden.ReplayMiss, match="company_tickers"),
        ):
            golden.load(con, client, ["NVDA"])

    def test_compares_outflow_as_positive_when_printed_in_parentheses(self):
        line = golden.ExpectedLine(
            accession="a",
            metric="capex",
            label="Purchases of property and equipment",
            freq="annual",
            period_end=dt.date(2025, 1, 26),
            value=-3236,
            scale=1_000_000,
        )

        assert golden.get_target(line) == 3_236_000_000
        assert golden.get_tolerance(line) == 500_000


class TestEval:
    def test_scores_one_when_every_line_matches(self, synthetic_root: Path, tmp_path: Path):
        result = fundamentals.score(make_config(tmp_path), synthetic_root)

        assert result.score == 1.0
        assert result.n == 10
        assert (result.eval, result.role, result.model) == ("fundamentals", "core", "none")
        assert result.prompt_version == "none"
        assert result.dataset_version == golden.hash_dataset(synthetic_root)
        assert result.metrics["tickers"] == {"TEST": {"matched": 10, "mismatched": 0, "unknown": 0}}
        assert result.metrics["mismatches"] == []

    def test_lists_line_when_expected_value_differs(self, synthetic_root: Path, tmp_path: Path):
        root = shutil.copytree(synthetic_root, tmp_path / "golden")
        path = root / "expected" / "TEST.toml"
        path.write_text(path.read_text(encoding="utf-8").replace("value = 130", "value = 131"))

        result = fundamentals.score(make_config(tmp_path), root)

        assert result.score == pytest.approx(0.9)
        [mismatch] = result.metrics["mismatches"]
        assert (mismatch["metric"], mismatch["freq"]) == ("revenue", "quarter")
        assert (mismatch["expected"], mismatch["actual"]) == (131.0, 130.0)
        assert result.dataset_version != golden.hash_dataset(synthetic_root)

    def test_raises_no_golden_when_no_expected_file_exists(self, tmp_path: Path):
        with pytest.raises(fundamentals.NoGolden, match=r"record\.py"):
            fundamentals.score(make_config(tmp_path), tmp_path)

    def test_exposes_run_when_loaded_by_tc_eval(self):
        module = thesis_evals.load_eval("fundamentals")

        assert callable(module.run)


@pytest.mark.parametrize("path", SPLIT_FILES, ids=lambda path: path.stem)
def test_drops_close_by_split_ratio_when_split_is_in_file(
    path: Path,
    con: duckdb.DuckDBPyConnection,
    cfg: Config,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(prices, "_download", lambda symbol, start: golden.read_price_frame(path))
    online = cfg.model_copy(update={"fetch": cfg.fetch.model_copy(update={"offline": False})})
    with Client(online, con, sleep=lambda seconds: None) as client:
        prices.load(con, client, [path.stem])
    bars = prices.get_prices(con, path.stem)

    for split in prices.get_splits(con, path.stem):
        before = bars[bars["date"] < split.date].iloc[-1]["close"]
        on_day = bars[bars["date"] == split.date].iloc[0]["close"]

        assert 0.8 * split.ratio <= before / on_day <= 1.25 * split.ratio


@pytest.mark.parametrize("path", PRICE_FILES, ids=lambda path: path.stem)
def test_stores_each_bar_once_when_loading_price_file_twice(
    path: Path,
    con: duckdb.DuckDBPyConnection,
    cfg: Config,
    monkeypatch: pytest.MonkeyPatch,
):
    frame = golden.read_price_frame(path)
    monkeypatch.setattr(prices, "_download", lambda symbol, start: frame)
    online = cfg.model_copy(update={"fetch": cfg.fetch.model_copy(update={"offline": False})})
    with Client(online, con, sleep=lambda seconds: None) as client:
        [first] = prices.load(con, client, [path.stem])
        [second] = prices.load(con, client, [path.stem])

    assert set(prices.SOURCE_COLUMNS) <= set(frame.columns)
    assert (first.rows_added, first.dropped) == (len(frame), {})
    assert (second.rows_added, second.rows_total) == (0, len(frame))
    assert list(prices.get_prices(con, path.stem)["date"]) == list(
        pd.DatetimeIndex(frame.index).date
    )


@pytest.mark.parametrize(
    "path",
    FRED_FILES
    or [pytest.param(None, marks=pytest.mark.skip(reason="no golden FRED file is recorded"))],
)
def test_stores_each_finite_observation_when_loading_fred_file(
    path: Path,
    con: duckdb.DuckDBPyConnection,
    cfg: Config,
    monkeypatch: pytest.MonkeyPatch,
):
    observations = json.loads(path.read_bytes())["observations"]
    name = next(n for n, s in cfg.fred.series.items() if s.id == path.stem)
    monkeypatch.setenv(cfg.fred.api_key_env, FAKE_KEY)
    with golden.connect(cfg, golden.GOLDEN_DIR, cfg.cache_path) as client:
        [result] = macro.load(con, client, [name])
    missing = sum(1 for item in observations if item["value"] == ".")

    assert result.rows_added == len(observations) - missing
    assert result.dropped == ({"missing": missing} if missing else {})
