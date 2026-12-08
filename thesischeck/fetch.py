import contextlib
import hashlib
import ipaddress
import json
import os
import socket
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import duckdb
import httpx
from pydantic import BaseModel

from thesischeck.config import Config, ConfigError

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

SCHEMES = ("http", "https")
BACKOFF_S = 1.0
MAX_WAIT_S = 60.0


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


def resolve_host(host: str) -> list[str]:
    """Return the addresses of `host` from the system resolver."""
    return [str(info[4][0]) for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]


def utc_now() -> datetime:
    return datetime.now(UTC)


def is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def is_public(address: str) -> bool:
    """Return True only for a globally routable unicast address."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded is not None and not is_public(str(embedded)):
            return False
    return ip.is_global and not (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def redact(url: httpx.URL, names: Sequence[str]) -> httpx.URL:
    for name in names:
        url = url.copy_remove_param(name)
    return url


def make_key(
    method: str, url: httpx.URL, *, body: bytes = b"", headers: Mapping[str, str] | None = None
) -> str:
    """Return the cache key. Pass `url` and `headers` without their secret parts."""
    canonical = url.copy_with(params=sorted(url.params.multi_items()), fragment=None)
    named = sorted((name.lower(), value) for name, value in (headers or {}).items())
    text = "\n".join([method, str(canonical), hashlib.sha256(body).hexdigest(), json.dumps(named)])
    return hashlib.sha256(text.encode()).hexdigest()


def get_delay(attempt: int, retry_after: str | None, now: datetime) -> float:
    """Return the wait before the next attempt: `Retry-After` when valid, else a backoff."""
    seconds = BACKOFF_S * 2**attempt
    value = (retry_after or "").strip()
    if value.isdigit():
        seconds = float(value)
    elif value:
        with contextlib.suppress(TypeError, ValueError):
            seconds = (parsedate_to_datetime(value) - now).total_seconds()
    return min(max(seconds, 0.0), MAX_WAIT_S)


def is_retryable(status: int) -> bool:
    return status == 429 or status >= 500


def check_scheme(url: httpx.URL, shown: str) -> None:
    if url.scheme not in SCHEMES or not url.host:
        raise Refused(shown, f"scheme {url.scheme!r} or host not allowed")


def read_body(response: httpx.Response, shown: str, max_bytes: int | None) -> bytes:
    if max_bytes is None:
        return response.read()
    length = response.headers.get("content-length", "")
    if length.isdigit() and int(length) > max_bytes:
        raise TooLarge(shown)
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > max_bytes:
            raise TooLarge(shown)
        chunks.append(chunk)
    return b"".join(chunks)


def write_atomic(path: Path, data: bytes) -> None:
    temp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


class Client(httpx.Client):
    """The client that `connect` returns. It caches, logs and guards every call.

    `clock` and `sleep` drive the rate limit and the retry waits. `resolve` maps a host name
    to its addresses for the public-host guard. `now` dates cache entries and log rows.
    Tests replace them with fakes.
    """

    def __init__(
        self,
        cfg: Config,
        con: duckdb.DuckDBPyConnection | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        resolve: Callable[[str], Sequence[str]] = resolve_host,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        super().__init__(transport=transport, timeout=cfg.fetch.timeout_s, follow_redirects=False)
        self.cfg = cfg
        self._con = con
        self._clock = clock
        self._sleep = sleep
        self._resolve = resolve
        self._now = now
        self._next_start: dict[str, float] = {}
        self._lock = threading.Lock()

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
        """Return the response body of a 2xx answer, from the cache when it is fresh enough.

        `max_age=None` means a cache entry never expires. Raises `NotFound` on 404, `Refused`
        on another error status after the retries or on a guard failure, `TooLarge` above
        `max_bytes` and `OfflineMiss` on a cache miss in offline mode. A name in
        `secret_params` is sent, but it is in no cache key, no log row and no `Response.url`.
        """
        target = httpx.URL(url).copy_merge_params(dict(params or {}))
        return self._call(
            "GET",
            target,
            source=source,
            headers=dict(headers or {}),
            content=None,
            key=make_key("GET", redact(target, secret_params)),
            secret_params=secret_params,
            secret_headers=(),
            max_age=max_age,
            public_only=public_only,
            max_redirects=max_redirects,
            max_bytes=max_bytes,
        )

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
        """Send `json` as the body. The cache, log, retry and offline rules of `get` apply.

        The cache key holds the body hash and every header not named in `secret_headers`.
        """
        content = encode_json(json)
        secret = {name.lower() for name in secret_headers}
        shown_headers = {k: v for k, v in (headers or {}).items() if k.lower() not in secret}
        target = httpx.URL(url)
        return self._call(
            "POST",
            target,
            source=source,
            headers={**(headers or {}), "Content-Type": "application/json"},
            content=content,
            key=make_key("POST", target, body=content, headers=shown_headers),
            secret_params=(),
            secret_headers=secret_headers,
            max_age=max_age,
            public_only=False,
            max_redirects=5,
            max_bytes=None,
        )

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
        """Write one `outbound` row. Without a store connection, do nothing."""
        if self._con is None:
            return
        called_at = self._now().astimezone(UTC).replace(tzinfo=None)
        self._con.execute(
            "INSERT INTO outbound VALUES (?, ?, ?, ?, ?, ?, ?)",
            [called_at, source, host, path, status, size, cache_hit],
        )

    def _call(
        self,
        method: str,
        target: httpx.URL,
        *,
        source: str,
        headers: dict[str, str],
        content: bytes | None,
        key: str,
        secret_params: Sequence[str],
        secret_headers: Sequence[str],
        max_age: timedelta | None,
        public_only: bool,
        max_redirects: int,
        max_bytes: int | None,
    ) -> Response:
        shown = str(redact(target, secret_params))
        check_scheme(target, shown)
        cached = self._read_cache(key, max_age, public_only)
        if cached is not None:
            self.log(
                source=source,
                host=target.host,
                path=target.path,
                status=cached.status,
                size=len(cached.content),
                cache_hit=True,
            )
            return cached
        if self.cfg.fetch.offline:
            raise OfflineMiss(shown)
        if source == "edgar":
            headers = {**headers, "User-Agent": self._get_edgar_agent()}

        statuses: list[int] = []
        size = 0
        try:
            final, status, body, response_headers = self._follow(
                method,
                target,
                source=source,
                headers=headers,
                content=content,
                secret_headers=secret_headers,
                shown=shown,
                public_only=public_only,
                max_redirects=max_redirects,
                max_bytes=max_bytes,
                statuses=statuses,
            )
            size = len(body)
        finally:
            if statuses:
                self.log(
                    source=source,
                    host=target.host,
                    path=target.path,
                    status=statuses[-1],
                    size=size,
                    cache_hit=False,
                )
        response = Response(
            status=status,
            content=body,
            url=str(redact(final, secret_params)),
            headers=response_headers,
            cache_hit=False,
        )
        self._write_cache(key, response, public_only)
        return response

    def _follow(
        self,
        method: str,
        url: httpx.URL,
        *,
        source: str,
        headers: dict[str, str],
        content: bytes | None,
        secret_headers: Sequence[str],
        shown: str,
        public_only: bool,
        max_redirects: int,
        max_bytes: int | None,
        statuses: list[int],
    ) -> tuple[httpx.URL, int, bytes, dict[str, str]]:
        dropped = {"authorization", "cookie", *(name.lower() for name in secret_headers)}
        for _ in range(max_redirects + 1):
            response = self._send(
                method,
                url,
                source=source,
                headers=headers,
                content=content,
                shown=shown,
                public_only=public_only,
                statuses=statuses,
            )
            try:
                status = response.status_code
                if not response.has_redirect_location:
                    if status == 404:
                        raise NotFound(shown)
                    if not 200 <= status < 300:
                        raise Refused(shown, f"status {status}")
                    return (
                        url,
                        status,
                        read_body(response, shown, max_bytes),
                        dict(response.headers),
                    )
                next_url = url.join(response.headers["location"])
            finally:
                response.close()
            check_scheme(next_url, shown)
            if status == 303 or (status in (301, 302) and method == "POST"):
                method, content = "GET", None
            if (next_url.scheme, next_url.host, next_url.port) != (url.scheme, url.host, url.port):
                headers = {k: v for k, v in headers.items() if k.lower() not in dropped}
            url = next_url
        raise Refused(shown, f"more than {max_redirects} redirects")

    def _send(
        self,
        method: str,
        url: httpx.URL,
        *,
        source: str,
        headers: dict[str, str],
        content: bytes | None,
        shown: str,
        public_only: bool,
        statuses: list[int],
    ) -> httpx.Response:
        target = url
        extensions: dict[str, Any] = {}
        if public_only:
            # Connect to the checked address, so a second DNS answer cannot point elsewhere.
            # TLS still verifies the certificate against the host name through SNI.
            # Connection: close stops the pool from reusing a socket for another host name.
            target = url.copy_with(host=self._check_host(url, shown))
            headers = {**headers, "Host": url.netloc.decode("ascii"), "Connection": "close"}
            extensions["sni_hostname"] = url.raw_host.decode("ascii")
        retries = self.cfg.fetch.retries
        attempt = 0
        while True:
            self._wait(source)
            request = self.build_request(
                method, target, headers=headers, content=content, extensions=extensions
            )
            try:
                response = self.send(request, stream=True, follow_redirects=False)
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt >= retries:
                    raise
                self._sleep(get_delay(attempt, None, self._now()))
                attempt += 1
                continue
            statuses.append(response.status_code)
            if attempt >= retries or not is_retryable(response.status_code):
                return response
            retry_after = response.headers.get("retry-after")
            response.close()
            self._sleep(get_delay(attempt, retry_after, self._now()))
            attempt += 1

    def _check_host(self, url: httpx.URL, shown: str) -> str:
        host = url.host
        try:
            addresses = [host] if is_ip(host) else list(self._resolve(url.raw_host.decode()))
        except OSError as error:
            raise Refused(shown, f"cannot resolve {host}") from error
        if not addresses:
            raise Refused(shown, f"cannot resolve {host}")
        for address in addresses:
            if not is_public(address):
                raise Refused(shown, f"{host} resolves to the non-public address {address}")
        return addresses[0]

    def _wait(self, source: str) -> None:
        rate = self.cfg.edgar.rate_per_s if source == "edgar" else self.cfg.fetch.rate_per_s
        if rate <= 0:
            return
        with self._lock:
            now = self._clock()
            start = max(now, self._next_start.get(source, now))
            self._next_start[source] = start + 1 / rate
        if start > now:
            self._sleep(start - now)

    def _get_edgar_agent(self) -> str:
        agent = (self.cfg.edgar.user_agent or "").strip()
        if not agent:
            raise ConfigError(
                "edgar.user_agent is empty. Set it in the config file to a name and an email."
            )
        return agent

    def _get_cache_paths(self, key: str) -> tuple[Path, Path]:
        folder = self.cfg.cache_path / "http" / key[:2]
        return folder / f"{key}.json", folder / f"{key}.body"

    def _read_cache(
        self, key: str, max_age: timedelta | None, public_only: bool
    ) -> Response | None:
        meta_path, body_path = self._get_cache_paths(key)
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            content = body_path.read_bytes()
            fetched_at = datetime.fromisoformat(meta["fetched_at"])
            response = Response(
                status=meta["status"],
                content=content,
                url=meta["url"],
                headers=meta["headers"],
                cache_hit=True,
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None
        # An entry stored without the guard must not answer a guarded call.
        if public_only and not meta.get("public_only"):
            return None
        # Offline mode serves a stale entry: it is the only data there is.
        expired = max_age is not None and self._now() - fetched_at > max_age
        if expired and not self.cfg.fetch.offline:
            return None
        return response

    def _write_cache(self, key: str, response: Response, public_only: bool) -> None:
        meta_path, body_path = self._get_cache_paths(key)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "status": response.status,
            "url": response.url,
            "headers": response.headers,
            "fetched_at": self._now().isoformat(),
            "public_only": public_only,
        }
        write_atomic(body_path, response.content)
        write_atomic(meta_path, json.dumps(meta).encode())


def encode_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def connect(
    cfg: Config,
    con: duckdb.DuckDBPyConnection | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> Client:
    """Return the client for `cfg.fetch`. Use it as a context manager.

    A test passes `transport` to replace the network. Without `con`, the client logs nothing.
    """
    return Client(cfg, con, transport=transport)
