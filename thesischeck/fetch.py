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
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path
from typing import Any, NamedTuple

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
REDIRECTS = (301, 302, 303, 307, 308)
CREDENTIAL_HEADERS = ("authorization", "cookie")
BACKOFF_S = 1.0
MAX_WAIT_S = 60.0


class OfflineMiss(LookupError):
    """The offline cache has no entry for the request."""

    def __init__(self, url: str) -> None:
        super().__init__(
            f"offline and not cached: {url}. Set fetch.offline = false in the config to fetch it."
        )
        self.url = url


class NotFound(LookupError):
    """The server answered 404."""

    def __init__(self, url: str) -> None:
        super().__init__(f"not found: {url}")
        self.url = url


class Refused(RuntimeError):
    """The request was refused, by the server, by the network or by the client policy."""

    def __init__(self, url: str, reason: str) -> None:
        super().__init__(f"refused {url}: {reason}")
        self.url = url
        self.reason = reason


class Redirected(Refused):
    """The client did not follow a redirect. The message holds no text that the server chose.

    `target` was not requested. It is `None` if it is not a valid http or https URL.
    """

    def __init__(self, url: str, reason: str, target: httpx.URL | None) -> None:
        super().__init__(url, reason)
        self.target = target


class TooLarge(RuntimeError):
    """The response body exceeds the size limit."""

    def __init__(self, url: str, limit: int) -> None:
        super().__init__(
            f"response larger than {limit} bytes: {url}. Raise max_bytes to accept it."
        )
        self.url = url
        self.limit = limit


class BadBody(RuntimeError):
    """The caller cannot use the body. A fetched body that fails is not cached."""

    def __init__(
        self, url: str, next_step: str = "It is not cached, so the next call fetches it again."
    ) -> None:
        super().__init__(f"the body of {url} does not parse. {next_step}")
        self.url = url


class Response(BaseModel):
    """A 2xx answer. `fetched_at` is the UTC time of the network fetch, without a zone."""

    status: int
    content: bytes
    url: str
    headers: dict[str, str]
    cache_hit: bool
    fetched_at: datetime


class Hop(NamedTuple):
    """The answer to one request of a redirect chain. `body` is empty unless the status is 2xx.

    `location` is the raw target of a redirect, or `None` if the answer is not a redirect.
    """

    status: int
    headers: httpx.Headers
    body: bytes
    location: str | None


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
        if ip.is_site_local:
            return False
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
    """Return `url` without its user info and without the query params in `names`."""
    url = url.copy_with(username=None, password=None)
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


def parse_json(body: bytes) -> Any:
    """Return the JSON value in `body`. Raise `ValueError` if it is not JSON or is too deep."""
    try:
        return json.loads(body)
    except RecursionError:
        raise ValueError("the JSON is nested too deep") from None


def read_number(text: str) -> float | None:
    """Return the number in a header value, or `None` if it is not only ASCII digits.

    It is a `float`, because `int` refuses more than 4300 digits and a `float` becomes infinite.
    """
    return float(text) if text.isascii() and text.isdigit() else None


def get_delay(attempt: int, retry_after: str | None, now: datetime) -> float:
    """Return the wait before the next attempt: `Retry-After` when valid, else a backoff."""
    seconds = BACKOFF_S * 2**attempt
    value = (retry_after or "").strip()
    number = read_number(value)
    if number is not None:
        seconds = number
    elif value:
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            seconds = (parsedate_to_datetime(value) - now).total_seconds()
    return min(max(seconds, 0.0), MAX_WAIT_S)


def is_retryable(status: int) -> bool:
    return status == 429 or status >= 500


def parse_url(url: str) -> httpx.URL:
    """Return `url` parsed. Raise `Refused` if it is not a valid URL."""
    try:
        return httpx.URL(url)
    except httpx.InvalidURL:
        # `redact` needs a parsed URL, so cut the query and the user info from the text.
        shown = url.partition("?")[0].rpartition("@")[2]
        raise Refused(shown, "the URL is not valid") from None


def check_scheme(url: httpx.URL, shown: str) -> None:
    if url.scheme not in SCHEMES:
        raise Refused(shown, f"scheme {url.scheme!r} is not allowed. Use http or https.")
    if not url.raw_host:
        raise Refused(shown, "the URL has no host")
    try:
        # The socket module encodes the host in this way, and httpx does not map its error.
        url.raw_host.decode("ascii").encode("idna")
        # `host` decodes punycode on each read, and httpx does not map that error either.
        _ = url.host
    except UnicodeError:
        raise Refused(shown, "a label of the host name is empty, too long or not valid") from None


def move_location(response: httpx.Response) -> None:
    """Move the location header of a redirect to `response.extensions`.

    `httpx.Client.send` parses the header even if it does not follow the redirect. For a target
    that is not valid it raises errors of its own, some of them with header text.
    """
    if response.status_code in REDIRECTS:
        response.extensions["location"] = response.headers.pop("location", None)


def join_redirect(url: httpx.URL, location: str, shown: str) -> httpx.URL:
    """Return the target of a redirect. Raise `Redirected` if it is not a valid http(s) URL."""
    try:
        target = url.join(location)
        check_scheme(target, shown)
    except (httpx.InvalidURL, ValueError, Refused):
        # `httpx.URL.join` calls `urllib.parse.urljoin`, which raises a plain `ValueError`.
        reason = "the redirect target is not a valid http or https URL"
        raise Redirected(shown, reason, None) from None
    return target


def read_body(response: httpx.Response, shown: str, max_bytes: int | None) -> bytes:
    if max_bytes is None:
        return response.read()
    length = read_number(response.headers.get("content-length", ""))
    if length is not None and length > max_bytes:
        raise TooLarge(shown, max_bytes)
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > max_bytes:
            raise TooLarge(shown, max_bytes)
        chunks.append(chunk)
    return b"".join(chunks)


def write_atomic(path: Path, data: bytes) -> None:
    temp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


class Client(httpx.Client):
    """The client that `connect` returns. It caches, retries, rate-limits and logs every call.

    `public_only` on a call adds the public-host guard. `clock` and `sleep` drive the rate
    limit and the retry waits. `resolve` maps a host name to its addresses for the guard.
    `now` dates cache entries and log rows. Tests replace them with fakes.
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
        # The jar stores nothing. The guard sends requests to an IP address, so hosts on one
        # address would share cookies, and the cache key does not hold a cookie.
        cookies = CookieJar(DefaultCookiePolicy(allowed_domains=()))
        super().__init__(
            transport=transport,
            timeout=cfg.fetch.timeout_s,
            follow_redirects=False,
            cookies=cookies,
            event_hooks={"response": [move_location]},
        )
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
        secret_headers: Sequence[str] = (),
        validate: Callable[[bytes], object] | None = None,
    ) -> Response:
        """Return the `Response` of a 2xx answer, from the cache when it is fresh enough.

        `max_age=None` means a cache entry never expires. A name in `secret_params` or
        `secret_headers` is sent, but it is in no cache key, no log row and no `Response.url`.
        The cache key holds every other header.
        A cross-origin redirect drops the secret headers, `Authorization` and `Cookie`.
        `validate` gets a fetched 2xx body and raises `ValueError` if the caller cannot use it.

        Raises:
        - `NotFound` on 404.
        - `Refused` on another error status after the retries, on a network or decoding error
          after the retries, on an invalid URL, or on a guard failure.
        - `TooLarge` when the body, fetched or cached, is above `max_bytes`.
        - `BadBody` when `validate` raises. The body is not cached.
        - `OfflineMiss` on a cache miss in offline mode.
        - `ConfigError` on a cache miss for `source="edgar"` without `edgar.user_agent`.
        """
        target = parse_url(url).copy_merge_params(dict(params or {}))
        secret = {name.lower() for name in secret_headers}
        shown_headers = {k: v for k, v in (headers or {}).items() if k.lower() not in secret}
        return self._call(
            "GET",
            target,
            source=source,
            headers=dict(headers or {}),
            content=None,
            key=make_key("GET", redact(target, secret_params), headers=shown_headers),
            secret_params=secret_params,
            secret_headers=secret,
            max_age=max_age,
            public_only=public_only,
            max_redirects=max_redirects,
            max_bytes=max_bytes,
            validate=validate,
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
        target = parse_url(url)
        return self._call(
            "POST",
            target,
            source=source,
            headers={**(headers or {}), "Content-Type": "application/json"},
            content=content,
            key=make_key("POST", target, body=content, headers=shown_headers),
            secret_params=(),
            secret_headers=secret,
            max_age=max_age,
            public_only=False,
            max_redirects=5,
            max_bytes=None,
            validate=None,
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
        self._con.execute(
            "INSERT INTO outbound (called_at, source, host, path, status, size, cache_hit) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [self.now(), source, host, path, status, size, cache_hit],
        )

    def now(self) -> datetime:
        """Return the current UTC time without a zone, the form of a store `TIMESTAMP`."""
        return self._now().astimezone(UTC).replace(tzinfo=None)

    def wait(self, source: str) -> None:
        """Block until `source` may start its next request under its rate limit."""
        rate = self.cfg.edgar.rate_per_s if source == "edgar" else self.cfg.fetch.rate_per_s
        if rate <= 0:
            return
        with self._lock:
            now = self._clock()
            start = max(now, self._next_start.get(source, now))
            self._next_start[source] = start + 1 / rate
        if start > now:
            self._sleep(start - now)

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
        secret_headers: set[str],
        max_age: timedelta | None,
        public_only: bool,
        max_redirects: int,
        max_bytes: int | None,
        validate: Callable[[bytes], object] | None,
    ) -> Response:
        shown = str(redact(target, secret_params))
        check_scheme(target, shown)
        cached = self._read_cache(key, max_age, public_only)
        if cached is not None:
            if max_bytes is not None and len(cached.content) > max_bytes:
                raise TooLarge(shown, max_bytes)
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
        dropped = {*CREDENTIAL_HEADERS, *secret_headers}
        if source == "edgar":
            # The agent names a person for the SEC. Another host must not see it.
            headers = {**headers, "User-Agent": self._get_edgar_agent()}
            dropped.add("user-agent")

        final, hop = self._follow(
            method,
            target,
            source=source,
            headers=headers,
            content=content,
            dropped=dropped,
            shown=shown,
            public_only=public_only,
            max_redirects=max_redirects,
            max_bytes=max_bytes,
        )
        if validate is not None:
            try:
                validate(hop.body)
            except ValueError:
                raise BadBody(shown) from None
        response = Response(
            status=hop.status,
            content=hop.body,
            url=str(redact(final, secret_params)),
            headers=dict(hop.headers),
            cache_hit=False,
            fetched_at=self.now(),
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
        dropped: set[str],
        shown: str,
        public_only: bool,
        max_redirects: int,
        max_bytes: int | None,
    ) -> tuple[httpx.URL, Hop]:
        for _ in range(max_redirects + 1):
            hop = self._send(
                method,
                url,
                source=source,
                headers=headers,
                content=content,
                shown=shown,
                public_only=public_only,
                max_bytes=max_bytes,
            )
            if hop.location is None:
                if hop.status == 404:
                    raise NotFound(shown)
                if not 200 <= hop.status < 300:
                    raise Refused(shown, f"status {hop.status}")
                return url, hop
            next_url = join_redirect(url, hop.location, shown)
            if hop.status == 303 or (hop.status in (301, 302) and method == "POST"):
                method, content = "GET", None
            if (next_url.scheme, next_url.host, next_url.port) != (url.scheme, url.host, url.port):
                headers = {k: v for k, v in headers.items() if k.lower() not in dropped}
            url = next_url
        raise Redirected(shown, f"more than {max_redirects} redirects", url)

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
        max_bytes: int | None,
    ) -> Hop:
        """Send one hop with its retries and write its `outbound` row. Status 0 is no answer."""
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
        status = size = 0
        failure = None
        try:
            for attempt in range(retries + 1):
                self.wait(source)
                request = self.build_request(
                    method, target, headers=headers, content=content, extensions=extensions
                )
                try:
                    response = self.send(request, stream=True, follow_redirects=False)
                    try:
                        status = response.status_code
                        if attempt < retries and is_retryable(status):
                            retry_after = response.headers.get("retry-after")
                            self._sleep(get_delay(attempt, retry_after, self._now()))
                            continue
                        body = b""
                        if 200 <= status < 300:
                            body = read_body(response, shown, max_bytes)
                        size = len(body)
                        location = response.extensions.get("location")
                        return Hop(status, response.headers, body, location)
                    finally:
                        response.close()
                except httpx.RequestError as error:
                    status, failure = 0, type(error).__name__
                if attempt < retries:
                    self._sleep(get_delay(attempt, None, self._now()))
            # Raised outside the except block, so the error keeps no link to the request URL,
            # which holds the secret params.
            raise Refused(shown, f"network error: {failure}")
        finally:
            self.log(
                source=source,
                host=url.host,
                path=url.path,
                status=status,
                size=size,
                cache_hit=False,
            )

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
            fetched_at = datetime.fromisoformat(meta["fetched_at"]).astimezone(UTC)
            response = Response(
                status=meta["status"],
                content=content,
                url=meta["url"],
                headers=meta["headers"],
                cache_hit=True,
                fetched_at=fetched_at.replace(tzinfo=None),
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
            "fetched_at": response.fetched_at.replace(tzinfo=UTC).isoformat(),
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
