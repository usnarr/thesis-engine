import datetime as dt
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

import duckdb
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from thesischeck import facts, fetch, macro, prices
from thesischeck.companies import (
    ITEM_ERRORS,
    Company,
    Coverage,
    LoadResult,
    NotLoaded,
    UnknownMetric,
    UnknownTicker,
)
from thesischeck.config import ConfigError
from thesischeck.facts import Fact, Freq, MetricDef, Statements, Value
from thesischeck.macro import MacroPoint
from thesischeck.prices import PriceBar
from thesischeck.serve import ErrorDetail, Store

router = APIRouter()

LoadSourceName = Literal["facts", "prices", "macro"]
LOAD_ORDER: tuple[LoadSourceName, ...] = get_args(LoadSourceName)
# An unknown ticker is an error of the request, not of the source, so it does not give a 502.
SOURCE_ERRORS = tuple(error for error in ITEM_ERRORS if error is not UnknownTicker)
NOT_FOUND: dict[int | str, dict[str, Any]] = {404: {"model": ErrorDetail}}


class MetricPage(BaseModel):
    items: list[MetricDef]


class ValuePage(BaseModel):
    items: list[Value]


class PricePage(BaseModel):
    items: list[PriceBar]


class MacroPage(BaseModel):
    items: list[MacroPoint]


class CoveragePage(BaseModel):
    items: list[Coverage]


class LoadRequest(BaseModel):
    tickers: list[str] = Field(default_factory=list)
    sources: list[LoadSourceName] = Field(default_factory=lambda: list(LOAD_ORDER))
    max_age_days: int | None = Field(default=None, ge=0)


class LoadPage(BaseModel):
    items: list[LoadResult]


@contextmanager
def map_errors() -> Iterator[None]:
    try:
        yield
    except (NotLoaded, UnknownTicker, UnknownMetric) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


def load_sources(
    con: duckdb.DuckDBPyConnection,
    client: fetch.Client,
    tickers: Sequence[str],
    sources: Sequence[LoadSourceName],
    *,
    bulk: Path | None = None,
    max_age: dt.timedelta | None = None,
) -> list[LoadResult]:
    """Run the requested loads in the order facts, prices, macro and return their results.

    The macro load covers every configured series, whatever `tickers` holds.
    A ticker or series that fails gets a result with an `error:` warning, and the loads go on.
    Raise `ConfigError` for a wrong config.
    """
    names = list(tickers)
    results: list[LoadResult] = []
    if "facts" in sources:
        results += facts.load(con, client, names, bulk=bulk, max_age=max_age)
    if "prices" in sources:
        results += prices.load(con, client, names, max_age=max_age)
    if "macro" in sources:
        results += macro.load(con, client, None, max_age=max_age)
    return results


def get_records(frame: pd.DataFrame, **extra: str) -> list[dict]:
    return [{**row, **extra} for row in frame.to_dict("records")]


@router.get("/fact-metrics")
def list_fact_metrics() -> MetricPage:
    return MetricPage(items=facts.list_metrics())


@router.get("/companies/{ticker}", responses=NOT_FOUND)
def get_company(ticker: str, con: Store) -> Company:
    with map_errors():
        return facts.get_company(con, ticker)


@router.get("/facts/{ticker}", responses=NOT_FOUND)
def get_statements(
    ticker: str,
    con: Store,
    freq: Freq = "quarter",
    n: Annotated[int, Query(ge=1, le=100)] = 5,
    as_of: dt.date | None = None,
) -> Statements:
    with map_errors():
        return facts.get_statements(con, ticker, freq=freq, as_of=as_of, n=n)


@router.get("/facts/{ticker}/{metric}", responses=NOT_FOUND)
def get_metric_series(
    ticker: str,
    metric: str,
    con: Store,
    freq: Freq = "quarter",
    n: Annotated[int | None, Query(ge=1, le=100)] = None,
    as_of: dt.date | None = None,
) -> ValuePage:
    with map_errors():
        return ValuePage(items=facts.get_series(con, ticker, metric, freq=freq, as_of=as_of, n=n))


@router.get("/fact/{fact_id}", responses=NOT_FOUND)
def get_fact(fact_id: str, con: Store) -> Fact:
    fact = facts.get_fact(con, fact_id)
    if fact is None:
        raise HTTPException(status_code=404, detail=f"Fact {fact_id} not found.")
    return fact


@router.get("/prices/{ticker}", responses=NOT_FOUND)
def get_price_bars(
    ticker: str,
    con: Store,
    start: dt.date | None = None,
    end: dt.date | None = None,
    as_of: dt.date | None = None,
) -> PricePage:
    with map_errors():
        frame = prices.get_prices(con, ticker, start=start, end=end, as_of=as_of)
    rows = get_records(frame, ticker=ticker.strip().upper())
    return PricePage(items=[PriceBar.model_validate(row) for row in rows])


@router.get("/macro/{name}", responses=NOT_FOUND)
def get_macro_points(
    name: str,
    con: Store,
    start: dt.date | None = None,
    end: dt.date | None = None,
    as_of: dt.date | None = None,
) -> MacroPage:
    with map_errors():
        frame = macro.get_series(con, name, start=start, end=end, as_of=as_of)
    rows = get_records(frame, name=name)
    return MacroPage(items=[MacroPoint.model_validate(row) for row in rows])


@router.get("/coverage", responses=NOT_FOUND)
def list_coverage(con: Store, ticker: Annotated[list[str] | None, Query()] = None) -> CoveragePage:
    with map_errors():
        return CoveragePage(items=facts.get_coverage(con, ticker))


@router.post(
    "/load",
    responses={500: {"model": ErrorDetail}, 502: {"model": ErrorDetail}},
)
def post_load(request: Request, body: LoadRequest, con: Store) -> LoadPage:
    """Run the loads. A ticker or series that fails is an item with an `error:` warning."""
    max_age = None if body.max_age_days is None else dt.timedelta(days=body.max_age_days)
    try:
        with fetch.connect(request.app.state.config, con) as client:
            items = load_sources(con, client, body.tickers, body.sources, max_age=max_age)
    except SOURCE_ERRORS as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except ConfigError as error:
        detail = f"The server configuration is wrong. {error}"
        raise HTTPException(status_code=500, detail=detail) from error
    return LoadPage(items=items)
