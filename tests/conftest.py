import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from thesischeck import llm, store
from thesischeck.config import Config, Models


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
    return Models(
        parse="fake/parse",
        extract="fake/extract",
        research="fake/research",
        write="fake/write",
        chat="fake/chat",
        judge="fake/judge",
        embed="fake/embed",
    )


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
