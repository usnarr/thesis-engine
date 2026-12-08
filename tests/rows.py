"""The filed rows of the test company TEST. Its fiscal years run February 1 to January 31."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import pandas as pd

FIXTURES = Path(__file__).parent / "fixtures"
CIK = "0000000001"
OTHER_CIK = "0000000002"


class Filing(NamedTuple):
    form: str
    fy: int
    fp: str
    filed: str
    accession: str


class Line(NamedTuple):
    metric: str
    filing: str
    start: str | None
    end: str
    value: float


FILINGS = {
    "q1_2024": Filing("10-Q", 2024, "Q1", "2023-05-20", "0000000000-23-000001"),
    "q2_2024": Filing("10-Q", 2024, "Q2", "2023-08-20", "0000000000-23-000002"),
    "q3_2024": Filing("10-Q", 2024, "Q3", "2023-11-20", "0000000000-23-000003"),
    "fy_2024": Filing("10-K", 2024, "FY", "2024-03-10", "0000000000-24-000001"),
    "q1_2025": Filing("10-Q", 2025, "Q1", "2024-05-20", "0000000000-24-000002"),
    "q2_2025": Filing("10-Q", 2025, "Q2", "2024-08-20", "0000000000-24-000003"),
    "q3_2025": Filing("10-Q", 2025, "Q3", "2024-11-20", "0000000000-24-000004"),
    "fy_2025": Filing("10-K", 2025, "FY", "2025-03-10", "0000000000-25-000001"),
    "q2_2026": Filing("10-Q", 2026, "Q2", "2025-08-20", "0000000000-25-000002"),
    "8k_2025": Filing("8-K", 2025, "Q3", "2024-11-14", "0000000000-24-000005"),
}
TEST_LINES = [
    Line("revenue", "q1_2024", "2023-02-01", "2023-04-30", 70.0),
    Line("revenue", "q2_2024", "2023-05-01", "2023-07-31", 80.0),
    Line("revenue", "q2_2024", "2023-02-01", "2023-07-31", 150.0),
    Line("revenue", "q3_2024", "2023-08-01", "2023-10-31", 90.0),
    Line("revenue", "q3_2024", "2023-02-01", "2023-10-31", 240.0),
    Line("revenue", "fy_2024", "2023-02-01", "2024-01-31", 340.0),
    Line("revenue", "q1_2025", "2024-02-01", "2024-04-30", 100.0),
    Line("revenue", "q2_2025", "2024-05-01", "2024-07-31", 120.0),
    Line("revenue", "q2_2025", "2024-02-01", "2024-07-31", 220.0),
    Line("revenue", "q3_2025", "2024-08-01", "2024-10-31", 130.0),
    Line("revenue", "q3_2025", "2024-02-01", "2024-10-31", 350.0),
    Line("revenue", "fy_2025", "2024-02-01", "2025-01-31", 500.0),
    Line("cfo", "q1_2025", "2024-02-01", "2024-04-30", 30.0),
    Line("cfo", "q2_2025", "2024-02-01", "2024-07-31", 70.0),
    Line("cfo", "q3_2025", "2024-02-01", "2024-10-31", 120.0),
    Line("cfo", "fy_2025", "2024-02-01", "2025-01-31", 180.0),
    Line("net_income", "q1_2025", "2024-02-01", "2024-04-30", 20.0),
    Line("net_income", "q2_2025", "2024-05-01", "2024-07-31", 25.0),
    Line("net_income", "q3_2025", "2024-08-01", "2024-10-31", 27.0),
    Line("net_income", "fy_2025", "2024-02-01", "2025-01-31", 100.0),
    Line("eps_diluted", "q1_2025", "2024-02-01", "2024-04-30", 2.00),
    Line("eps_diluted", "q2_2025", "2024-05-01", "2024-07-31", 2.45),
    Line("eps_diluted", "q3_2025", "2024-08-01", "2024-10-31", 2.60),
    Line("eps_diluted", "fy_2025", "2024-02-01", "2025-01-31", 9.71),
    Line("shares_diluted", "q1_2025", "2024-02-01", "2024-04-30", 10.0),
    Line("shares_diluted", "q2_2025", "2024-05-01", "2024-07-31", 10.2),
    Line("shares_diluted", "q3_2025", "2024-08-01", "2024-10-31", 10.4),
    Line("shares_diluted", "fy_2025", "2024-02-01", "2025-01-31", 10.3),
]
RESTATED = Line("revenue", "q2_2026", "2024-05-01", "2024-07-31", 118.0)
TAGS = {
    "revenue": "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
    "cfo": "us-gaap:NetCashProvidedByUsedInOperatingActivities",
    "net_income": "us-gaap:NetIncomeLoss",
    "eps_diluted": "us-gaap:EarningsPerShareDiluted",
    "shares_diluted": "us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding",
    "cash": "us-gaap:CashAndCashEquivalentsAtCarryingValue",
    "working_capital_change": "us-gaap:IncreaseDecreaseInOperatingCapital",
    "shares_outstanding": "dei:EntityCommonStockSharesOutstanding",
    "other_income": "us-gaap:OtherNonoperatingIncomeExpense",
}
UNITS = {
    "revenue": "USD",
    "cfo": "USD",
    "net_income": "USD",
    "eps_diluted": "USD/shares",
    "shares_diluted": "shares",
    "cash": "USD",
    "working_capital_change": "USD",
    "shares_outstanding": "shares",
    "other_income": "USD",
}


def build_rows(lines: Iterable[Line]) -> list[dict[str, Any]]:
    """Return company-facts unit rows for `lines`, with the extra keys `metric` and `unit`."""
    rows: list[dict[str, Any]] = []
    for line in lines:
        filing = FILINGS[line.filing]
        row: dict[str, Any] = {
            "metric": line.metric,
            "unit": UNITS[line.metric],
            "end": line.end,
            "val": line.value,
            "accn": filing.accession,
            "fy": filing.fy,
            "fp": filing.fp,
            "form": filing.form,
            "filed": filing.filed,
        }
        if line.start is not None:
            row["start"] = line.start
        rows.append(row)
    return rows


def make_document(lines: Iterable[Line], taxonomy: str | None = None) -> dict[str, Any]:
    """Return the company-facts document of TEST. `taxonomy` replaces the taxonomy of every tag."""
    found: dict[str, Any] = {}
    for row in build_rows(lines):
        prefix, concept = TAGS[row["metric"]].split(":")
        units = found.setdefault(taxonomy or prefix, {}).setdefault(concept, {"units": {}})
        item = {key: value for key, value in row.items() if key not in ("metric", "unit")}
        units["units"].setdefault(row["unit"], []).append(item)
    return {"cik": int(CIK), "entityName": "Test Corp", "facts": found}


def make_sec_list(companies: Iterable[tuple[str, str, str]]) -> bytes:
    """Return the SEC ticker file for `(ticker, cik, name)` rows."""
    rows = {
        str(index): {"cik_str": int(cik), "ticker": ticker, "title": name}
        for index, (ticker, cik, name) in enumerate(companies)
    }
    return json.dumps(rows).encode()


def make_submissions(cik: str) -> bytes:
    return json.dumps(
        {
            "cik": cik,
            "sic": "3674",
            "fiscalYearEnd": "0131",
            "formerNames": [{"name": "Test Old Corp", "from": "2001-01-01", "to": "2010-01-01"}],
        }
    ).encode()


def read_price_frame(name: str = "TEST") -> pd.DataFrame:
    """Return a price fixture in the shape of the source frame: a zoned date index named Date."""
    frame = pd.read_csv(FIXTURES / "prices" / f"{name}.csv", parse_dates=["Date"])
    frame = frame.set_index("Date")
    frame.index = pd.DatetimeIndex(frame.index).tz_localize("America/New_York")
    return frame


def read_fred_series(request: httpx.Request) -> bytes:
    """Return the FRED fixture for the `series_id` of `request`."""
    return (FIXTURES / "fred" / f"{request.url.params['series_id']}.json").read_bytes()
