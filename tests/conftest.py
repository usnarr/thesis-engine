import datetime as dt
import hashlib
import json
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from thesischeck.filings import Document
    from thesischeck.passages import Passage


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
def newer_store(config: Config, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write a store of schema version 18 for code that knows 17 steps."""
    monkeypatch.setattr(store, "MIGRATIONS", ("SELECT 1",) * 17, raising=False)
    with duckdb.connect(str(config.store_path)) as con:
        con.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
        con.execute("INSERT INTO schema_version VALUES (18)")
    return config.store_path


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


@pytest.fixture
def filing_text() -> str:
    return (
        "Item 1. Business\n\n"
        "Test Corp sells chips to café owners.\n\n"
        "Item 7. Results\n\n"
        "Revenue for fiscal 2025 was $43.0 billion, up 12% from a year ago.\n\n"
        "Segment | Revenue\nCompute | 30.0\nNetworking | 13.0"
    )


@pytest.fixture
def filing(filing_text: str) -> "Document":
    from thesischeck.filings import Document

    return Document(
        doc_id="0000000001-26-000001",
        ticker="TEST",
        doc_type="10-K",
        title="Test Corp annual report",
        url="https://www.sec.gov/Archives/edgar/data/1/000000000126000001/test.htm",
        period_end=dt.date(2025, 12, 31),
        known_at=dt.date(2026, 2, 20),
        private=False,
        sha256=hashlib.sha256(filing_text.encode()).hexdigest(),
        chars=len(filing_text),
        fetched_at=dt.datetime(2026, 2, 21, 9, 30, tzinfo=dt.UTC),
    )


@pytest.fixture
def filing_passages(filing: "Document", filing_text: str) -> "list[Passage]":
    """Return the passages of `filing`: one per section body, then one table."""
    from thesischeck.passages import Passage

    parts = [
        ("item_1", "Test Corp sells chips to café owners.", False),
        ("item_7", "Revenue for fiscal 2025 was $43.0 billion, up 12% from a year ago.", False),
        ("item_7", "Segment | Revenue\nCompute | 30.0\nNetworking | 13.0", True),
    ]
    return [
        Passage(
            passage_id=f"{filing.doc_id}#{seq:05d}",
            ticker=filing.ticker,
            doc_id=filing.doc_id,
            doc_type=filing.doc_type,
            section=section,
            seq=seq,
            text=text,
            offset=filing_text.index(text),
            is_table=is_table,
            known_at=filing.known_at,
            private=filing.private,
        )
        for seq, (section, text, is_table) in enumerate(parts)
    ]
