"""Record the golden files from SEC, Yahoo and FRED. Run it by hand, with network:

    uv run python tests/golden/record.py [--edgar] [--prices] [--fred] [TICKER ...]

No flag records all three sources. `--edgar` needs `edgar.user_agent` in the config.
`--fred` needs the environment variable that `fred.api_key_env` names.
Pytest does not collect this file.
"""

import os
import sys

if __name__ == "__main__":
    # First, because an exception during the slow imports below must not print a path.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import tracebacks

    tracebacks.hide()

import argparse
import datetime as dt
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from recording import Leak, check_private, dump_json, list_private, read_config

from thesischeck import companies, edgar, facts, fetch, macro, prices, tagmap
from thesischeck.config import ConfigError

GOLDEN_DIR = Path(__file__).resolve().parent
TICKERS = ("NVDA", "MSFT", "INTC", "COST", "JPM")
SPLIT_TICKER = "NVDA"
PRICE_DAYS = 30
FRED_SERIES = "DGS10"
SUBMISSION_KEYS = ("cik", "name", "sic", "sicDescription", "fiscalYearEnd", "formerNames")
SOURCE_COLUMNS = [*prices.SOURCE_COLUMNS, "Dividends", "Stock Splits"]


def write_file(path: Path, data: bytes, private: Mapping[str, str]) -> None:
    """Write `data` to `path`. Raise `Leak` without a write if it holds a private string."""
    check_private(path.name, data, private)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"wrote {path.relative_to(GOLDEN_DIR).as_posix()}  {len(data)} bytes")


def cut_facts(document: dict[str, Any], tags: set[str]) -> dict[str, Any]:
    """Return `document` with only the concepts in `tags`. Rows and values stay as filed."""
    kept: dict[str, Any] = {}
    for taxonomy, concepts in (document.get("facts") or {}).items():
        chosen = {
            concept: body for concept, body in concepts.items() if f"{taxonomy}:{concept}" in tags
        }
        if chosen:
            kept[taxonomy] = chosen
    return {"cik": document.get("cik"), "entityName": document.get("entityName"), "facts": kept}


def cut_submissions(document: dict[str, Any]) -> dict[str, Any]:
    return {key: document[key] for key in SUBMISSION_KEYS if key in document}


def record_edgar(client: fetch.Client, tickers: Sequence[str], private: Mapping[str, str]) -> None:
    listing = client.get(companies.SEC_TICKERS_URL, source="edgar").content
    found = companies.parse_sec_rows(listing, {})
    missing = [ticker for ticker in tickers if ticker not in found]
    if missing:
        raise SystemExit(f"not in the SEC ticker file: {', '.join(missing)}")
    rows = {
        str(index): {"cik_str": int(found[t][0]), "ticker": t, "title": found[t][1]}
        for index, t in enumerate(tickers)
    }
    write_file(GOLDEN_DIR / "edgar" / "company_tickers.json", dump_json(rows), private)
    tags = set(facts.index_tags(tagmap.load_map()))
    for ticker in tickers:
        cik = found[ticker][0]
        document = edgar.get_company_facts(client, cik)
        write_file(
            GOLDEN_DIR / "edgar" / f"CIK{cik}.json", dump_json(cut_facts(document, tags)), private
        )
        submissions = edgar.get_submissions(client, cik)
        write_file(
            GOLDEN_DIR / "edgar" / f"submissions_CIK{cik}.json",
            dump_json(cut_submissions(submissions)),
            private,
        )


def pick_window(frame: pd.DataFrame, ticker: str, today: dt.date) -> pd.DataFrame:
    """Return 30 trading days: around the newest split for the split ticker, else the newest.

    A bar dated today may hold a session that has not closed, so the window ends before today.
    """
    days = pd.DatetimeIndex(frame.index).date
    closed = frame.loc[days < today]
    if ticker != SPLIT_TICKER:
        return closed.tail(PRICE_DAYS)
    splits = [day for day, ratio in zip(days, frame["Stock Splits"], strict=True) if ratio > 0]
    if not splits:
        raise SystemExit(f"{ticker} has no split in the source frame")
    position = int((pd.DatetimeIndex(closed.index).date < max(splits)).sum())
    first = max(position - PRICE_DAYS // 2, 0)
    return closed.iloc[first : first + PRICE_DAYS]


def record_prices(tickers: Sequence[str], private: Mapping[str, str]) -> None:
    today = dt.date.today()
    for ticker in tickers:
        start = dt.date(2010, 1, 1) if ticker == SPLIT_TICKER else today - dt.timedelta(days=90)
        frame = prices._download(ticker, start)
        window = pick_window(frame, ticker, today)
        out = window[SOURCE_COLUMNS].copy()
        out.index = pd.DatetimeIndex(out.index).strftime("%Y-%m-%d")
        out.index.name = "Date"
        write_file(GOLDEN_DIR / "prices" / f"{ticker}.csv", out.to_csv().encode(), private)


def record_fred(client: fetch.Client, key: str, private: Mapping[str, str]) -> None:
    response = client.get(
        macro.FRED_URL,
        source="fred",
        params={
            "series_id": FRED_SERIES,
            "api_key": key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": str(PRICE_DAYS),
        },
        secret_params=("api_key",),
        max_age=dt.timedelta(0),
    )
    document = json.loads(response.content)
    write_file(GOLDEN_DIR / "fred" / f"{FRED_SERIES}.json", dump_json(document), private)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record the golden files.")
    parser.add_argument("tickers", nargs="*", default=list(TICKERS))
    parser.add_argument("--edgar", action="store_true")
    parser.add_argument("--prices", action="store_true")
    parser.add_argument("--fred", action="store_true")
    args = parser.parse_args(argv)
    every = not (args.edgar or args.prices or args.fred)
    tickers = [companies.clean_ticker(t) for t in args.tickers]
    try:
        cfg = read_config()
        key = macro.get_api_key(cfg.fred) if every or args.fred else None
        private = list_private(cfg, key)
        with fetch.connect(cfg) as client:
            if every or args.edgar:
                record_edgar(client, tickers, private)
            if every or args.prices:
                record_prices(tickers, private)
            if key:
                record_fred(client, key, private)
    except (ConfigError, Leak, fetch.Refused, fetch.NotFound, fetch.BadBody) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
