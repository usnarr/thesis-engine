"""Replay the recorded golden files into a store and check the filed statement lines.

The golden files live in `tests/golden/`. `record.py` there writes them, by hand, with network.
"""

import datetime as dt
import hashlib
import re
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import duckdb
import httpx
import pandas as pd
from pydantic import BaseModel

from thesischeck import companies, facts, fetch, macro, periods
from thesischeck.config import Config

GOLDEN_DIR = Path(__file__).resolve().parents[2] / "golden"
OUTFLOWS = frozenset({"capex", "acquisitions", "buybacks", "dividends", "debt_repaid"})
FACTS_PATH = re.compile(r"/api/xbrl/companyfacts/CIK(\d{10})\.json")
SUBMISSIONS_PATH = re.compile(r"/submissions/CIK(\d{10})\.json")
# The replay never leaves the machine, so the SEC user agent needs no contact.
REPLAY_AGENT = "thesischeck golden replay"

Freq = Literal["quarter", "annual", "ytd", "ttm"]
Status = Literal["matched", "mismatched", "unknown"]


class ReplayMiss(RuntimeError):
    """A request asked for a URL that no golden file answers."""

    def __init__(self, url: str) -> None:
        super().__init__(f"no golden file answers {url}. Record it with tests/golden/record.py.")
        self.url = url


class Filing(BaseModel):
    accession: str
    form: str
    filed: dt.date
    period_end: dt.date


class ExpectedLine(BaseModel):
    """One printed line of a filed statement.

    `value` is the printed number with its printed sign. `value * scale` is in source units.
    `decimals` is the count of printed decimals. The tolerance is half of the last printed digit.
    An `absent` line is not in the statement. It expects no value and the `coverage` status.
    """

    accession: str
    metric: str
    label: str
    freq: Freq
    period_end: dt.date
    value: float | None = None
    scale: float = 1.0
    decimals: int = 0
    absent: bool = False
    coverage: Literal["missing", "not_applicable"] | None = None


class Expected(BaseModel):
    ticker: str
    filings: list[Filing]
    lines: list[ExpectedLine]

    def get_filing(self, accession: str) -> Filing:
        for filing in self.filings:
            if filing.accession == accession:
                return filing
        raise ValueError(f"{self.ticker}: no filing {accession} in the expected file")


class Outcome(BaseModel):
    ticker: str
    accession: str
    metric: str
    freq: Freq
    period_end: dt.date
    expected: float | None
    actual: float | None
    status: Status
    note: str = ""


def read_expected(path: Path) -> Expected:
    """Parse one `expected/<TICKER>.toml` file. Raise `ValueError` if a line names no filing."""
    expected = Expected.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    for line in expected.lines:
        expected.get_filing(line.accession)
    return expected


def list_expected(root: Path = GOLDEN_DIR) -> list[Expected]:
    return [read_expected(path) for path in sorted((root / "expected").glob("*.toml"))]


def list_tickers(root: Path = GOLDEN_DIR) -> list[str]:
    """Return the tickers whose company-facts and submissions files are recorded, sorted."""
    path = root / "edgar" / "company_tickers.json"
    if not path.is_file():
        return []
    dropped: dict[str, int] = {}
    found = companies.parse_sec_rows(path.read_bytes(), dropped)
    return sorted(
        ticker
        for ticker, (cik, _) in found.items()
        if (root / "edgar" / f"CIK{cik}.json").is_file()
        and (root / "edgar" / f"submissions_CIK{cik}.json").is_file()
    )


def list_price_files(root: Path = GOLDEN_DIR) -> list[Path]:
    return sorted((root / "prices").glob("*.csv"))


def read_price_frame(path: Path) -> pd.DataFrame:
    """Return a golden price file in the shape of the source frame: a zoned date index."""
    frame = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
    frame.index = pd.DatetimeIndex(frame.index).tz_localize("America/New_York")
    return frame


def hash_dataset(root: Path = GOLDEN_DIR) -> str:
    """Return the first 16 hex digits of a hash over the names and bytes of the expected files."""
    digest = hashlib.sha256()
    for path in sorted((root / "expected").glob("*.toml")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def find_file(root: Path, url: httpx.URL) -> Path | None:
    address = f"{url.scheme}://{url.host}{url.path}"
    if address == companies.SEC_TICKERS_URL:
        return root / "edgar" / "company_tickers.json"
    if address == macro.FRED_URL:
        return root / "fred" / f"{url.params.get('series_id', '')}.json"
    if url.host == "data.sec.gov":
        if match := FACTS_PATH.fullmatch(url.path):
            return root / "edgar" / f"CIK{match[1]}.json"
        if match := SUBMISSIONS_PATH.fullmatch(url.path):
            return root / "edgar" / f"submissions_CIK{match[1]}.json"
    return None


def make_transport(root: Path) -> httpx.MockTransport:
    """Return a transport that answers each request with its golden file, else raises."""

    def answer(request: httpx.Request) -> httpx.Response:
        path = find_file(root, request.url)
        if path is None or not path.is_file():
            raise ReplayMiss(f"{request.url.scheme}://{request.url.host}{request.url.path}")
        return httpx.Response(200, content=path.read_bytes())

    return httpx.MockTransport(answer)


def connect(cfg: Config, root: Path, cache: Path) -> fetch.Client:
    """Return a client that reads the golden files of `root` and caches below `cache`.

    The client keeps no rate limit, so a replay never sleeps.
    """
    replay = cfg.model_copy(
        update={
            "cache_path": cache,
            "fetch": cfg.fetch.model_copy(update={"offline": False, "rate_per_s": 0}),
            "edgar": cfg.edgar.model_copy(update={"user_agent": REPLAY_AGENT, "rate_per_s": 0}),
        }
    )
    return fetch.Client(replay, transport=make_transport(root))


def load(
    con: duckdb.DuckDBPyConnection, client: fetch.Client, tickers: Sequence[str]
) -> list[companies.LoadResult]:
    """Load the companies and the facts of `tickers`. Raise `ValueError` if a facts load fails."""
    companies.load_companies(con, client)
    results = facts.load(con, client, tickers)
    failed = [
        f"{r.key}: {', '.join(r.warnings) or 'no rows'}"
        for r in results
        if r.rows_total == 0 or any(w.startswith("error:") for w in r.warnings)
    ]
    if failed:
        raise ValueError(f"golden facts load failed: {'; '.join(failed)}")
    return results


def get_tolerance(line: ExpectedLine) -> float:
    return 0.5 * line.scale * 10.0**-line.decimals


def get_target(line: ExpectedLine) -> float | None:
    """Return the printed value in source units and in the engine sign."""
    if line.value is None:
        return None
    value = line.value * line.scale
    return abs(value) if line.metric in OUTFLOWS else value


def find_value(values: Sequence[facts.Value], period_end: dt.date) -> facts.Value | None:
    return next((v for v in values if periods.is_near(v.period_end, period_end)), None)


def read_engine(
    con: duckdb.DuckDBPyConnection, ticker: str, line: ExpectedLine, as_of: dt.date
) -> facts.Value | None:
    """Return the engine value for one line, or None when no period matches."""
    if line.freq == "ttm":
        value = facts.ttm(con, ticker, line.metric, as_of=as_of)
        return value if periods.is_near(value.period_end, line.period_end) else None
    if line.freq == "annual":
        series = facts.get_series(con, ticker, line.metric, freq="annual", as_of=as_of)
        return find_value(series, line.period_end)
    quarters = facts.get_series(con, ticker, line.metric, freq="quarter", as_of=as_of)
    found = find_value(quarters, line.period_end)
    if found is None or line.freq == "quarter":
        return found
    year = [
        q
        for q in quarters
        if q.fiscal_year == found.fiscal_year and q.period_end <= found.period_end
    ]
    if any(q.value is None for q in year):
        return found.model_copy(update={"value": None})
    return found.model_copy(update={"value": sum(q.value or 0.0 for q in year)})


def check_line(con: duckdb.DuckDBPyConnection, expected: Expected, line: ExpectedLine) -> Outcome:
    as_of = expected.get_filing(line.accession).filed
    target = get_target(line)
    outcome = Outcome(
        ticker=expected.ticker,
        accession=line.accession,
        metric=line.metric,
        freq=line.freq,
        period_end=line.period_end,
        expected=target,
        actual=None,
        status="unknown",
    )
    try:
        value = read_engine(con, expected.ticker, line, as_of)
    except (companies.NotLoaded, companies.UnknownMetric, companies.UnknownTicker) as error:
        return outcome.model_copy(update={"note": str(error)})
    if value is None:
        return outcome.model_copy(update={"note": "no period ends on this date"})
    outcome = outcome.model_copy(update={"actual": value.value, "note": ",".join(value.warnings)})
    if line.absent:
        return check_absent(con, outcome, line, value)
    if value.value is None or target is None:
        return outcome
    matched = abs(value.value - target) <= get_tolerance(line)
    return outcome.model_copy(update={"status": "matched" if matched else "mismatched"})


def check_absent(
    con: duckdb.DuckDBPyConnection, outcome: Outcome, line: ExpectedLine, value: facts.Value
) -> Outcome:
    """Match an absent line: no value, a `missing_input` warning and the expected coverage."""
    coverage = next(
        (c for c in facts.get_coverage(con, [outcome.ticker]) if c.metric == line.metric), None
    )
    matched = (
        value.value is None
        and f"missing_input:{line.metric}" in value.warnings
        and coverage is not None
        and coverage.status == line.coverage
    )
    note = f"{outcome.note} coverage:{coverage.status if coverage else 'none'}".strip()
    return outcome.model_copy(
        update={"status": "matched" if matched else "mismatched", "note": note}
    )


def check_ticker(con: duckdb.DuckDBPyConnection, expected: Expected) -> list[Outcome]:
    return [check_line(con, expected, line) for line in expected.lines]


def summarize(outcomes: Sequence[Outcome]) -> dict[str, object]:
    """Return the eval metrics: counts per ticker and every line that did not match."""
    tickers: dict[str, dict[str, int]] = {}
    for outcome in outcomes:
        counts = tickers.setdefault(outcome.ticker, {"matched": 0, "mismatched": 0, "unknown": 0})
        counts[outcome.status] += 1
    return {
        "tickers": tickers,
        "mismatches": [o.model_dump(mode="json") for o in outcomes if o.status != "matched"],
    }
