import json
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer
from rows import (
    CIK,
    OTHER_CIK,
    TEST_LINES,
    make_document,
    make_sec_list,
    make_submissions,
    read_fred_series,
    read_price_frame,
)
from web import Web, get_facts_url, get_submissions_url

from thesischeck import companies, facts, llm, macro, prices, store
from thesischeck.config import Config, Models
from thesischeck.demo import fake_models


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    # asyncio on Windows builds its self-pipe from a loopback socket pair, so loopback stays open.
    connect = socket.socket.connect

    def connect_loopback_only(sock: socket.socket, address: Any) -> None:
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise RuntimeError(f"Tests must not open network connections: {address}")
        connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect_loopback_only)


@pytest.fixture
def models() -> Models:
    return fake_models()


@pytest.fixture
def config(tmp_path: Path, models: Models) -> Config:
    return Config(
        store_path=tmp_path / "store.duckdb",
        cache_path=tmp_path / "cache",
        models=models,
        otlp_endpoint="http://127.0.0.1:9/v1/traces",
    )


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def provider(config: Config, exporter: InMemorySpanExporter) -> Iterator[TracerProvider]:
    provider = llm.make_tracer_provider(config, exporter)
    yield provider
    provider.shutdown()


@pytest.fixture
def memory_spans(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    make = llm.make_tracer_provider
    monkeypatch.setattr(llm, "make_tracer_provider", lambda config, _=None: make(config, exporter))
    return exporter


@pytest.fixture
def locked_store(monkeypatch: pytest.MonkeyPatch) -> None:
    def connect(path: Path) -> duckdb.DuckDBPyConnection:
        raise duckdb.IOException(f'IO Error: Could not set lock on file "{path}":\r\n\nin use')

    monkeypatch.setattr(store, "connect", connect)


@pytest.fixture
def tracer(provider: TracerProvider) -> Tracer:
    return provider.get_tracer("tests")


@pytest.fixture
def con(config: Config) -> Iterator[duckdb.DuckDBPyConnection]:
    con = store.connect(config.store_path)
    yield con
    con.close()


@pytest.fixture
def session(
    config: Config, con: duckdb.DuckDBPyConnection, tracer: Tracer
) -> Iterator[llm.Session]:
    with llm.open_run(config, con, tracer, kind="test") as session:
        yield session


@pytest.fixture
def cfg(config: Config) -> Config:
    return config.model_copy(update={"fetch": config.fetch.model_copy(update={"offline": True})})


@pytest.fixture
def client(cfg: Config) -> Iterator[httpx.Client]:
    from thesischeck import fetch

    transport = httpx.MockTransport(lambda request: httpx.Response(404))
    client = fetch.connect(cfg, transport=transport)
    yield client
    client.close()


@pytest.fixture
def web() -> Iterator[Web]:
    web = Web()
    yield web
    web.close()


@pytest.fixture
def universe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "universe.csv"
    path.write_text("ticker,sector\nTEST,Energy\nTESTB,Energy\nOTHER,Energy\n", encoding="utf-8")
    monkeypatch.setattr(companies, "UNIVERSE_PATH", path)
    return path


@pytest.fixture
def source(web: Web, universe: Path, config: Config, monkeypatch: pytest.MonkeyPatch) -> Web:
    """Serve TEST and TESTB on one CIK and OTHER without facts.

    Fake the price download and the FRED key.
    """
    web.pages[companies.SEC_TICKERS_URL] = make_sec_list(
        [("TEST", CIK, "Test Corp"), ("TESTB", CIK, "Test Corp"), ("OTHER", OTHER_CIK, "Other")]
    )
    web.pages[get_submissions_url(CIK)] = make_submissions(CIK)
    web.pages[get_submissions_url(OTHER_CIK)] = make_submissions(OTHER_CIK)
    web.pages[get_facts_url(CIK)] = json.dumps(make_document(TEST_LINES)).encode()
    web.pages[macro.FRED_URL] = read_fred_series
    monkeypatch.setattr(prices, "_download", lambda symbol, start: read_price_frame())
    monkeypatch.setenv(config.fred.api_key_env, "fake-test-value")
    return web


@pytest.fixture
def stocked(con: duckdb.DuckDBPyConnection, cfg: Config, source: Web) -> duckdb.DuckDBPyConnection:
    """Return the store after the companies, facts, prices and macro loads of TEST."""
    client = source.connect(cfg, con)
    companies.load_companies(con, client)
    facts.load(con, client, ["TEST"])
    prices.load(con, client, ["TEST"])
    macro.load(con, client, ["us10y"])
    return con
