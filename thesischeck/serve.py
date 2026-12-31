from collections.abc import Iterator
from importlib.metadata import version
from types import ModuleType
from typing import Annotated

import duckdb
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from opentelemetry.sdk.trace.export import SpanExporter
from pydantic import BaseModel

from thesischeck import store
from thesischeck.config import Config


class Health(BaseModel):
    status: str
    version: str


class RunPage(BaseModel):
    items: list[store.RunSummary]
    total: int


class RunDetail(store.RunSummary):
    error: str | None
    trace_url: str | None
    by_role: list[store.RoleUsage]


class EvalPage(BaseModel):
    items: list[store.EvalResult]


class ErrorDetail(BaseModel):
    detail: str


def trace_url(phoenix_base_url: str, trace_id: str | None) -> str | None:
    if not trace_id:
        return None
    return f"{phoenix_base_url.rstrip('/')}/redirects/traces/{trace_id}"


def open_store(request: Request) -> Iterator[duckdb.DuckDBPyConnection]:
    con = store.connect(request.app.state.config.store_path)
    try:
        yield con
    finally:
        con.close()


Store = Annotated[duckdb.DuckDBPyConnection, Depends(open_store)]


def list_router_modules() -> tuple[ModuleType, ...]:
    """Return the modules whose `router` the app includes. A slice adds one line here."""
    # Slice modules may import serve, so they load inside this function.
    from thesischeck import api_documents, api_facts, demo

    return (demo, api_facts, api_documents)


def create_app(config: Config, exporter: SpanExporter | None = None) -> FastAPI:
    """Build the app. Runs started through it export spans to `exporter`, else to OTLP."""
    app = FastAPI(title="ThesisCheck engine", version=version("thesischeck"))
    app.state.config = config
    app.state.exporter = exporter
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["*"],
    )

    @app.exception_handler(duckdb.IOException)
    def report_locked_store(request: Request, error: duckdb.IOException) -> JSONResponse:
        detail = (
            "The store is in use by another tc process. Stop that process, then try again. "
            f"If no other process uses the store, its file is damaged. {error}"
        )
        return JSONResponse(status_code=503, content={"detail": detail})

    @app.exception_handler(store.StoreVersionError)
    def report_store_version(request: Request, error: store.StoreVersionError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.get("/health")
    def get_health() -> Health:
        return Health(status="ok", version=version("thesischeck"))

    @app.get("/runs")
    def list_runs(
        con: Store,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> RunPage:
        items, total = store.list_run_summaries(con, limit, offset)
        return RunPage(items=items, total=total)

    @app.get("/runs/{run_id}", responses={404: {"model": ErrorDetail}})
    def get_run(run_id: str, con: Store) -> RunDetail:
        run = store.get_run(con, run_id)
        summary = store.get_run_summary(con, run_id)
        if run is None or summary is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id} not found.")
        return RunDetail(
            **summary.model_dump(),
            error=run.error,
            trace_url=trace_url(config.phoenix_base_url, run.trace_id),
            by_role=store.list_role_usage(con, run_id),
        )

    @app.get("/evals")
    def list_evals(con: Store) -> EvalPage:
        return EvalPage(items=store.list_eval_results(con))

    for module in list_router_modules():
        app.include_router(module.router)
    return app


def serve(config: Config) -> None:
    # Parallel requests conflict when each of them creates the tables or runs a migration step.
    store.connect(config.store_path).close()
    uvicorn.run(create_app(config), host=config.api_host, port=config.api_port)
