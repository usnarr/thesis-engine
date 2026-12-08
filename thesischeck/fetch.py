from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

import duckdb
import httpx
from pydantic import BaseModel

from thesischeck.config import Config

DDL = """
CREATE TABLE IF NOT EXISTS outbound (
    called_at TIMESTAMP NOT NULL,
    source VARCHAR NOT NULL,
    host VARCHAR NOT NULL,
    path VARCHAR NOT NULL,
    status INTEGER NOT NULL,
    size BIGINT NOT NULL,
    cache_hit BOOLEAN NOT NULL
);
"""


class OfflineMiss(LookupError):
    """The offline cache has no entry for the request."""

    def __init__(self, url: str) -> None:
        super().__init__(f"offline and not cached: {url}")
        self.url = url


class NotFound(LookupError):
    """The server answered 404."""

    def __init__(self, url: str) -> None:
        super().__init__(f"not found: {url}")
        self.url = url


class Refused(RuntimeError):
    """The request was refused, by the server or by the client policy."""

    def __init__(self, url: str, reason: str) -> None:
        super().__init__(f"refused {url}: {reason}")
        self.url = url
        self.reason = reason


class TooLarge(RuntimeError):
    """The response body exceeds the size limit."""

    def __init__(self, url: str) -> None:
        super().__init__(f"response too large: {url}")
        self.url = url


class Response(BaseModel):
    status: int
    content: bytes
    url: str
    headers: dict[str, str]
    cache_hit: bool


class Client(httpx.Client):
    """The client that `connect` returns. It caches, logs and guards every call."""

    def get(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        url: str,
        *,
        source: str,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        secret_params: Sequence[str] = (),
        max_age: timedelta | None = None,
        public_only: bool = False,
        max_redirects: int = 5,
        max_bytes: int | None = None,
    ) -> Response:
        raise NotImplementedError

    def post(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        url: str,
        *,
        source: str,
        json: Any,
        headers: Mapping[str, str] | None = None,
        secret_headers: Sequence[str] = (),
        max_age: timedelta | None = None,
    ) -> Response:
        raise NotImplementedError

    def log(
        self,
        *,
        source: str,
        host: str,
        path: str,
        status: int,
        size: int,
        cache_hit: bool,
    ) -> None:
        raise NotImplementedError


def connect(
    cfg: Config,
    con: duckdb.DuckDBPyConnection | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> Client:
    """Return the client for `cfg.fetch`. Use it as a context manager.

    A test passes `transport` to replace the network. Without `con`, the client logs nothing.
    """
    raise NotImplementedError
