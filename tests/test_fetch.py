import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import httpx
import pytest

from thesischeck import fetch
from thesischeck.config import Config, ConfigError

Handler = Callable[[httpx.Request], httpx.Response]
START = datetime(2026, 1, 5, 12, 0, tzinfo=UTC)
PUBLIC_IP = "93.184.216.34"
BAD_HOST_URLS = ["http://" + "a" * 64 + ".com/", "http://a..com/"]
INVALID_URLS = [*BAD_HOST_URLS, "http://[::1"]


class Fakes:
    """A fake clock, sleep and wall time that move together, and a transport that records."""

    def __init__(self, handler: Handler) -> None:
        self.t = 0.0
        self.day = START
        self.sleeps: list[float] = []
        self.requests: list[httpx.Request] = []
        self.starts: list[float] = []
        self.handler = handler

    def clock(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds

    def now(self) -> datetime:
        return self.day + timedelta(seconds=self.t)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.starts.append(self.t)
        return self.handler(request)


class BrokenStream(httpx.SyncByteStream):
    """A body that breaks after its first chunk, like a connection reset."""

    def __iter__(self) -> Iterator[bytes]:
        yield b"part"
        raise httpx.RemoteProtocolError("peer closed connection")


def ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=b"body", headers={"X-Test": "1"})


def setup(
    config: Config,
    handler: Handler = ok,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
    hosts: Mapping[str, Sequence[str]] | None = None,
    resolve: Callable[[str], Sequence[str]] | None = None,
    offline: bool = False,
    rate: float = 5,
    user_agent: str | None = None,
) -> tuple[fetch.Client, Fakes]:
    cfg = config.model_copy(
        update={
            "fetch": config.fetch.model_copy(update={"offline": offline, "rate_per_s": rate}),
            "edgar": config.edgar.model_copy(update={"user_agent": user_agent}),
        }
    )
    fakes = Fakes(handler)
    table = hosts or {}

    def resolve_fake(host: str) -> Sequence[str]:
        if host not in table:
            raise OSError(f"unknown host {host}")
        return table[host]

    client = fetch.Client(
        cfg,
        con,
        transport=httpx.MockTransport(fakes.handle),
        clock=fakes.clock,
        sleep=fakes.sleep,
        resolve=resolve or resolve_fake,
        now=fakes.now,
    )
    return client, fakes


def statuses(*codes: int) -> Handler:
    queue = iter(codes)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(queue), content=b"done")

    return handler


def redirects(path_to_location: dict[str, str]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        location = path_to_location.get(request.url.path)
        if location is None:
            return httpx.Response(200, content=b"final")
        return httpx.Response(302, headers={"Location": location})

    return handler


def outbound_rows(con: duckdb.DuckDBPyConnection) -> list[tuple]:
    return con.execute(
        "SELECT source, host, path, status, size, cache_hit FROM outbound ORDER BY called_at"
    ).fetchall()


def cache_files(cfg: Config) -> Iterator[Path]:
    return (path for path in (cfg.cache_path / "http").rglob("*") if path.is_file())


class TestConnect:
    def test_client_exposes_config_when_connected(self, cfg: Config):
        with fetch.connect(cfg) as client:
            assert client.cfg is cfg

    def test_now_is_utc_without_zone_when_clock_is_fake(self, config: Config):
        client, fakes = setup(config)
        fakes.sleep(60)

        assert client.now() == datetime(2026, 1, 5, 12, 1)


class TestCache:
    def test_second_call_reads_cache_when_url_repeats(self, config: Config):
        client, fakes = setup(config)

        first = client.get("https://example.com/a", source="test")
        second = client.get("https://example.com/a", source="test")

        assert len(fakes.requests) == 1
        assert (first.cache_hit, second.cache_hit) == (False, True)
        assert second.content == first.content == b"body"
        assert second.url == first.url
        assert second.headers == first.headers

    def test_sends_again_when_entry_is_older_than_max_age(self, config: Config):
        client, fakes = setup(config)

        client.get("https://example.com/a", source="test")
        fakes.day += timedelta(hours=2)
        second = client.get("https://example.com/a", source="test", max_age=timedelta(hours=1))

        assert len(fakes.requests) == 2
        assert second.cache_hit is False

    def test_reads_cache_when_max_age_is_none_and_entry_is_old(self, config: Config):
        client, fakes = setup(config)

        client.get("https://example.com/a", source="test")
        fakes.day += timedelta(days=400)
        second = client.get("https://example.com/a", source="test", max_age=None)

        assert len(fakes.requests) == 1
        assert second.cache_hit is True

    def test_raises_offline_miss_when_offline_and_not_cached(self, config: Config):
        client, fakes = setup(config, offline=True)

        with pytest.raises(fetch.OfflineMiss):
            client.get("https://example.com/a", source="test")

        assert fakes.requests == []

    def test_serves_stale_entry_when_offline(self, config: Config):
        online, _ = setup(config)
        online.get("https://example.com/a", source="test")
        offline, fakes = setup(config, offline=True)
        fakes.day += timedelta(days=30)

        response = offline.get("https://example.com/a", source="test", max_age=timedelta(days=1))

        assert response.cache_hit is True
        assert fakes.requests == []

    def test_does_not_cache_when_status_is_an_error(self, config: Config):
        client, fakes = setup(config, statuses(404, 200))

        with pytest.raises(fetch.NotFound):
            client.get("https://example.com/a", source="test")
        response = client.get("https://example.com/a", source="test")

        assert response.cache_hit is False
        assert len(fakes.requests) == 2

    def test_raises_too_large_naming_the_limit_when_cached_body_exceeds_max_bytes(
        self, config: Config
    ):
        client, fakes = setup(config)
        client.get("https://example.com/a", source="test")

        with pytest.raises(fetch.TooLarge, match="larger than 3 bytes"):
            client.get("https://example.com/a", source="test", max_bytes=3)

        assert len(fakes.requests) == 1

    def test_guarded_call_skips_entry_when_stored_without_guard(self, config: Config):
        client, fakes = setup(config, hosts={"example.com": [PUBLIC_IP]})

        client.get("https://example.com/a", source="test")
        guarded = client.get("https://example.com/a", source="test", public_only=True)
        again = client.get("https://example.com/a", source="test", public_only=True)

        assert (guarded.cache_hit, again.cache_hit) == (False, True)
        assert len(fakes.requests) == 2

    def test_fetched_at_is_the_time_of_the_fetch_when_response_comes_from_cache(
        self, config: Config
    ):
        client, fakes = setup(config)

        first = client.get("https://example.com/a", source="test")
        fakes.day += timedelta(hours=2)
        second = client.get("https://example.com/a", source="test")

        assert second.cache_hit is True
        assert first.fetched_at == second.fetched_at == datetime(2026, 1, 5, 12, 0)

    def test_sends_again_when_get_header_differs(self, config: Config):
        client, fakes = setup(
            config, lambda request: httpx.Response(200, text=request.headers["Accept"])
        )

        bodies = [
            client.get("https://example.com/a", source="test", headers={"Accept": accept}).content
            for accept in ("text/html", "application/json", "text/html")
        ]

        assert bodies == [b"text/html", b"application/json", b"text/html"]
        assert len(fakes.requests) == 2


class TestSecretParams:
    def test_secret_stays_out_of_key_log_and_cache_when_param_is_secret(
        self, config: Config, con: duckdb.DuckDBPyConnection
    ):
        client, fakes = setup(config, con=con)

        first = client.get(
            "https://example.com/series",
            source="fred",
            params={"api_key": "K", "id": "X"},
            secret_params=("api_key",),
        )
        second = client.get("https://example.com/series", source="fred", params={"id": "X"})

        [meta_path] = [path for path in cache_files(client.cfg) if path.suffix == ".json"]
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert fakes.requests[0].url.params["api_key"] == "K"
        assert len(fakes.requests) == 1
        assert second.cache_hit is True
        assert "api_key" not in first.url
        assert meta["url"] == "https://example.com/series?id=X"
        assert all(b"api_key" not in path.read_bytes() for path in cache_files(client.cfg))
        assert all("K" not in str(value) for row in outbound_rows(con) for value in row)

    def test_key_ignores_param_order_when_params_are_equal(self):
        one = fetch.make_key("GET", httpx.URL("https://example.com/s?a=1&b=2"))
        two = fetch.make_key("GET", httpx.URL("https://example.com/s?b=2&a=1"))

        assert one == two


class TestRetry:
    def test_returns_body_when_server_recovers_after_two_503s(self, config: Config):
        client, fakes = setup(config, statuses(503, 503, 200))

        response = client.get("https://example.com/a", source="test")

        assert response.content == b"done"
        assert len(fakes.requests) == 3

    def test_raises_when_503_outlasts_the_retries(self, config: Config):
        client, fakes = setup(config, statuses(503, 503, 503, 503))
        assert client.cfg.fetch.retries == 3

        with pytest.raises(fetch.Refused, match="503"):
            client.get("https://example.com/a", source="test")

        assert len(fakes.requests) == 4

    def test_raises_not_found_without_retry_when_status_is_404(self, config: Config):
        client, fakes = setup(config, statuses(404))

        with pytest.raises(fetch.NotFound):
            client.get("https://example.com/a", source="test")

        assert len(fakes.requests) == 1

    def test_sleeps_for_retry_after_when_429_has_the_header(self, config: Config):
        responses = iter(
            [httpx.Response(429, headers={"Retry-After": "2"}), httpx.Response(200, content=b"x")]
        )
        client, fakes = setup(config, lambda request: next(responses))

        client.get("https://example.com/a", source="test")

        assert 2.0 in fakes.sleeps

    def test_backs_off_when_503_has_no_retry_after(self, config: Config):
        client, fakes = setup(config, statuses(503, 503, 200), rate=0)

        client.get("https://example.com/a", source="test")

        assert fakes.sleeps == [1.0, 2.0]

    def test_caps_wait_when_retry_after_is_long(self, config: Config):
        responses = iter(
            [httpx.Response(429, headers={"Retry-After": "86400"}), httpx.Response(200)]
        )
        client, fakes = setup(config, lambda request: next(responses), rate=0)

        client.get("https://example.com/a", source="test")

        assert fakes.sleeps == [fetch.MAX_WAIT_S]

    def test_retries_when_transport_raises_remote_protocol_error(self, config: Config):
        calls = iter([True, False])

        def handler(request: httpx.Request) -> httpx.Response:
            if next(calls):
                raise httpx.RemoteProtocolError("peer closed connection", request=request)
            return httpx.Response(200, content=b"done")

        client, fakes = setup(config, handler)

        response = client.get("https://example.com/a", source="test")

        assert response.content == b"done"
        assert len(fakes.requests) == 2

    @pytest.mark.parametrize("max_bytes", [None, 100])
    def test_retries_when_connection_resets_in_the_middle_of_the_body(
        self, config: Config, max_bytes: int | None
    ):
        calls = iter([True, False])

        def handler(request: httpx.Request) -> httpx.Response:
            if next(calls):
                return httpx.Response(200, stream=BrokenStream())
            return httpx.Response(200, content=b"whole")

        client, fakes = setup(config, handler)

        response = client.get("https://example.com/a", source="test", max_bytes=max_bytes)

        assert response.content == b"whole"
        assert len(fakes.requests) == 2

    def test_raises_refused_without_secret_when_network_fails_after_retries(self, config: Config):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        client, fakes = setup(config, handler)

        with pytest.raises(fetch.Refused, match="network error: ConnectError") as caught:
            client.get(
                "https://example.com/a",
                source="test",
                params={"api_key": "SECRET"},
                secret_params=("api_key",),
            )

        assert len(fakes.requests) == 4
        assert "SECRET" not in str(caught.value)
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None

    def test_raises_refused_without_secret_when_body_does_not_decode(self, config: Config):
        def handler(request: httpx.Request) -> httpx.Response:
            headers = {"Content-Encoding": "gzip"}
            return httpx.Response(200, headers=headers, content=iter([b"not gzip"]))

        client, _ = setup(config, handler)

        with pytest.raises(fetch.Refused, match="network error: DecodingError") as caught:
            client.get(
                "https://example.com/a",
                source="test",
                params={"api_key": "SECRET"},
                secret_params=("api_key",),
            )

        assert "SECRET" not in str(caught.value)
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None

    def test_reads_retry_after_when_value_is_an_http_date(self):
        now = datetime(2026, 1, 5, 12, 0, 0, tzinfo=UTC)

        delay = fetch.get_delay(0, "Mon, 05 Jan 2026 12:00:05 GMT", now)

        assert delay == 5.0

    @pytest.mark.parametrize(
        ("value", "delay"),
        [
            ("\u00b2", fetch.BACKOFF_S),
            ("\u0665", fetch.BACKOFF_S),
            (f"Mon, 05 Jan {'9' * 20} 12:00:05 GMT", fetch.BACKOFF_S),
            (f"Mon, 05 Jan {'9' * 5000} 12:00:05 GMT", fetch.BACKOFF_S),
            ("9" * 5000, fetch.MAX_WAIT_S),
        ],
        ids=["superscript digit", "Arabic digit", "long year", "longer year", "long number"],
    )
    def test_gives_backoff_or_limit_when_retry_after_is_not_a_usable_number(
        self, value: str, delay: float
    ):
        assert fetch.get_delay(0, value, START) == delay


class TestRateLimit:
    def test_spaces_request_starts_when_rate_is_ten_per_second(self, config: Config):
        client, fakes = setup(config, rate=10)

        for k in range(25):
            client.get(f"https://example.com/{k}", source="test")

        for k, start in enumerate(fakes.starts):
            assert start >= k * 0.1 - 1e-9
        assert fakes.starts[24] >= 2.4 - 1e-9

    def test_no_source_waits_when_two_sources_call_at_once(self, config: Config):
        client, fakes = setup(config, rate=10)

        client.get("https://example.com/a", source="a")
        client.get("https://example.com/b", source="b")

        assert fakes.starts == [0.0, 0.0]
        assert fakes.sleeps == []

    def test_uses_edgar_rate_when_source_is_edgar(self, config: Config):
        client, fakes = setup(config, rate=1, user_agent="Test test@example.com")
        assert client.cfg.edgar.rate_per_s == 10

        client.get("https://example.com/1", source="edgar")
        client.get("https://example.com/2", source="edgar")

        assert fakes.starts[1] == pytest.approx(0.1)


class TestEdgar:
    def test_sends_config_user_agent_when_source_is_edgar(self, config: Config):
        client, fakes = setup(config, user_agent="Test test@example.com")

        client.get("https://example.com/a", source="edgar", headers={"User-Agent": "other"})

        assert fakes.requests[0].headers["User-Agent"] == "Test test@example.com"

    @pytest.mark.parametrize("user_agent", [None, "", "  "])
    def test_raises_config_error_naming_the_key_when_user_agent_is_empty(
        self, config: Config, user_agent: str | None
    ):
        client, fakes = setup(config, user_agent=user_agent)

        with pytest.raises(ConfigError, match=r"edgar\.user_agent"):
            client.get("https://example.com/a", source="edgar")

        assert fakes.requests == []


class TestRedirects:
    def test_response_url_is_the_last_hop_when_server_redirects(self, config: Config):
        client, _ = setup(config, redirects({"/a": "/b"}))

        response = client.get("https://example.com/a", source="test")

        assert response.url.endswith("/b")
        assert response.content == b"final"

    def test_refuses_when_redirects_exceed_max_redirects(self, config: Config):
        chain = {f"/{k}": f"/{k + 1}" for k in range(6)}
        client, fakes = setup(config, redirects(chain), hosts={"example.com": [PUBLIC_IP]})

        with pytest.raises(fetch.Refused, match="redirects"):
            client.get("https://example.com/0", source="test", public_only=True, max_redirects=5)

        assert len(fakes.requests) == 6

    @pytest.mark.parametrize("max_redirects", [0, 5])
    @pytest.mark.parametrize(
        "location",
        [
            "zqscheme://zqhost/zq",
            "zq" * 4000 + "://zqhost/",
            "javascript:zq(1)",
            "http://[::zq",
            "https://zqhost:zq/",
            "/zq\x01",
            "https://" + "zq" * 32 + ".com/",
            "https://xn--a.com/zq",
            "https:////[zq]",
            "https:////zq]",
        ],
        ids=[
            "scheme",
            "long scheme",
            "javascript",
            "bracket",
            "port",
            "control character",
            "long label",
            "punycode",
            "brackets after four slashes",
            "closing bracket after four slashes",
        ],
    )
    def test_refusal_holds_no_header_text_when_redirect_target_is_invalid(
        self, config: Config, location: str, max_redirects: int
    ):
        client, fakes = setup(config, redirects({"/a": location}))

        with pytest.raises(fetch.Redirected) as caught:
            client.get("https://example.com/a", source="test", max_redirects=max_redirects)

        assert str(caught.value) == (
            "refused https://example.com/a: the redirect target is not a valid http or https URL"
        )
        assert caught.value.target is None
        assert len(fakes.requests) == 1

    def test_returns_first_body_when_a_200_answer_has_a_location(self, config: Config):
        client, fakes = setup(
            config,
            lambda request: httpx.Response(
                200, content=request.url.path.encode(), headers={"Location": "/b"}
            ),
        )

        response = client.get("https://example.com/a", source="test")

        assert response.content == b"/a"
        assert response.headers["location"] == "/b"
        assert len(fakes.requests) == 1

    def test_follows_redirects_up_to_max_redirects(self, config: Config):
        chain = {f"/{k}": f"/{k + 1}" for k in range(5)}
        client, _ = setup(config, redirects(chain), hosts={"example.com": [PUBLIC_IP]})

        response = client.get("https://example.com/0", source="test", public_only=True)

        assert response.url == "https://example.com/5"

    def test_drops_credentials_and_secret_header_when_redirect_changes_host(self, config: Config):
        client, fakes = setup(config, redirects({"/a": "https://other.example/b"}))
        sent = {"Authorization": "x", "Cookie": "c=1", "X-Key": "T1", "X-Plain": "p"}

        client.get("https://example.com/a", source="test", headers=sent, secret_headers=("x-key",))

        first, second = (request.headers for request in fakes.requests)
        assert {"authorization", "cookie", "x-key", "x-plain"} <= set(first)
        assert not {"authorization", "cookie", "x-key"} & set(second)
        assert second["x-plain"] == "p"

    def test_keeps_headers_when_redirect_stays_on_the_host(self, config: Config):
        client, fakes = setup(config, redirects({"/a": "/b"}))

        client.get(
            "https://example.com/a",
            source="test",
            headers={"Authorization": "x", "X-Key": "T1"},
            secret_headers=("x-key",),
        )

        assert fakes.requests[1].headers["authorization"] == "x"
        assert fakes.requests[1].headers["x-key"] == "T1"

    def test_drops_edgar_user_agent_when_redirect_changes_host(self, config: Config):
        agent = "Test test@example.com"
        client, fakes = setup(
            config, redirects({"/a": "https://other.example/b"}), user_agent=agent
        )

        client.get("https://example.com/a", source="edgar")

        assert fakes.requests[0].headers["user-agent"] == agent
        assert fakes.requests[1].headers["user-agent"] != agent

    def test_keeps_secret_header_out_of_key_when_get_names_it(self, config: Config):
        client, fakes = setup(config)

        for token in ("T1", "T2"):
            client.get(
                "https://example.com/a",
                source="test",
                headers={"X-Key": token},
                secret_headers=("x-key",),
            )

        assert len(fakes.requests) == 1

    @pytest.mark.parametrize("status", [301, 302, 303])
    def test_sends_get_without_body_when_post_is_redirected(self, config: Config, status: int):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/search":
                return httpx.Response(status, headers={"Location": "/result"})
            return httpx.Response(200, content=b"final")

        client, fakes = setup(config, handler)

        client.post("https://example.com/search", source="s", json={"q": "a"})

        assert [(r.method, r.url.path) for r in fakes.requests] == [
            ("POST", "/search"),
            ("GET", "/result"),
        ]
        assert fakes.requests[1].content == b""

    def test_keeps_post_and_body_when_status_is_307(self, config: Config):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/search":
                return httpx.Response(307, headers={"Location": "/again"})
            return httpx.Response(200, content=b"final")

        client, fakes = setup(config, handler)

        client.post("https://example.com/search", source="s", json={"q": "a"})

        assert fakes.requests[1].method == "POST"
        assert fakes.requests[1].content == b'{"q":"a"}'


class TestPublicOnly:
    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:8000/runs",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://0.0.0.0/",
            "http://224.0.0.1/",
            "http://[fec0::1]/",
            "http://private.test/",
            "http://link-local.test/",
        ],
    )
    def test_refuses_without_request_when_host_is_not_public(self, config: Config, url: str):
        hosts = {"private.test": ["10.0.0.5"], "link-local.test": ["169.254.1.1"]}
        client, fakes = setup(config, hosts=hosts)

        with pytest.raises(fetch.Refused):
            client.get(url, source="web", public_only=True)

        assert fakes.requests == []

    def test_refuses_without_request_when_host_is_localhost(self, config: Config):
        client, fakes = setup(config, resolve=fetch.resolve_host)

        with pytest.raises(fetch.Refused):
            client.get("http://localhost/", source="web", public_only=True)

        assert fakes.requests == []

    def test_refuses_when_any_address_of_the_host_is_private(self, config: Config):
        client, fakes = setup(config, hosts={"mixed.test": [PUBLIC_IP, "10.0.0.5"]})

        with pytest.raises(fetch.Refused):
            client.get("http://mixed.test/", source="web", public_only=True)

        assert fakes.requests == []

    def test_refuses_when_host_does_not_resolve(self, config: Config):
        client, fakes = setup(config)

        with pytest.raises(fetch.Refused, match="resolve"):
            client.get("http://nowhere.test/", source="web", public_only=True)

        assert fakes.requests == []

    def test_refuses_at_the_hop_when_public_url_redirects_to_loopback(self, config: Config):
        client, fakes = setup(
            config, redirects({"/a": "http://127.0.0.1/admin"}), hosts={"example.com": [PUBLIC_IP]}
        )

        with pytest.raises(fetch.Refused):
            client.get("https://example.com/a", source="web", public_only=True)

        assert len(fakes.requests) == 1

    @pytest.mark.parametrize("url", ["file:///x", "ftp://x"])
    def test_refuses_without_request_when_scheme_is_not_http(self, config: Config, url: str):
        client, fakes = setup(config)

        with pytest.raises(fetch.Refused):
            client.get(url, source="web", public_only=True)

        assert fakes.requests == []

    @pytest.mark.parametrize("url", INVALID_URLS)
    def test_refuses_without_request_when_url_is_invalid(self, config: Config, url: str):
        client, fakes = setup(config, resolve=fetch.resolve_host)

        with pytest.raises(fetch.Refused):
            client.get(url, source="web", public_only=True)

        assert fakes.requests == []

    @pytest.mark.parametrize("url", BAD_HOST_URLS)
    def test_refuses_at_the_hop_when_redirect_host_is_invalid(self, config: Config, url: str):
        client, fakes = setup(config, redirects({"/a": url}))

        with pytest.raises(fetch.Refused):
            client.get("https://example.com/a", source="web")

        assert len(fakes.requests) == 1

    def test_sends_no_cookie_when_two_hosts_share_an_address(self, config: Config):
        client, fakes = setup(
            config,
            lambda request: httpx.Response(200, headers={"Set-Cookie": "sid=1; Path=/"}),
            hosts={"one.test": [PUBLIC_IP], "two.test": [PUBLIC_IP]},
        )

        client.get("http://one.test/", source="web", public_only=True)
        client.get("http://two.test/", source="web", public_only=True)

        assert [request.url.host for request in fakes.requests] == [PUBLIC_IP, PUBLIC_IP]
        assert "cookie" not in fakes.requests[1].headers

    def test_connects_to_checked_address_when_public_only(self, config: Config):
        client, fakes = setup(config, hosts={"example.com": [PUBLIC_IP]})

        response = client.get("https://example.com/page", source="web", public_only=True)

        request = fakes.requests[0]
        assert request.url.host == PUBLIC_IP
        assert request.headers["Host"] == "example.com"
        assert request.headers["Connection"] == "close"
        assert request.extensions["sni_hostname"] == "example.com"
        assert response.url == "https://example.com/page"

    def test_sends_request_when_loopback_and_not_public_only(self, config: Config):
        client, fakes = setup(config)

        response = client.get("http://127.0.0.1:8000/runs", source="test")

        assert response.status == 200
        assert fakes.requests[0].url.host == "127.0.0.1"


class TestMaxBytes:
    def test_counts_the_bytes_when_content_length_is_not_an_ascii_number(self, config: Config):
        headers = {b"Content-Length": b"\xb2"}
        client, _ = setup(config, lambda _: httpx.Response(200, headers=headers, content=b"body"))

        response = client.get("https://example.com/a", source="test", max_bytes=100)

        assert response.content == b"body"

    def test_raises_too_large_when_content_length_has_thousands_of_digits(self, config: Config):
        headers = {"Content-Length": "9" * 5000}
        client, _ = setup(config, lambda _: httpx.Response(200, headers=headers, content=b"body"))

        with pytest.raises(fetch.TooLarge):
            client.get("https://example.com/a", source="test", max_bytes=100)

    @pytest.mark.parametrize("chunked", [False, True])
    def test_raises_too_large_when_body_exceeds_max_bytes(self, config: Config, chunked: bool):
        def handler(request: httpx.Request) -> httpx.Response:
            if chunked:
                return httpx.Response(200, content=iter([b"x" * 60, b"x" * 41]))
            return httpx.Response(200, content=b"x" * 101)

        client, _ = setup(config, handler)

        with pytest.raises(fetch.TooLarge):
            client.get("https://example.com/a", source="test", max_bytes=100)

    def test_returns_body_when_size_equals_max_bytes(self, config: Config):
        client, _ = setup(config, lambda request: httpx.Response(200, content=b"x" * 100))

        response = client.get("https://example.com/a", source="test", max_bytes=100)

        assert len(response.content) == 100


class TestOutbound:
    def test_writes_one_row_per_call_when_store_is_given(
        self, config: Config, con: duckdb.DuckDBPyConnection
    ):
        client, _ = setup(config, con=con)

        client.get("https://example.com/a?q=1", source="test")
        client.get("https://example.com/a?q=1", source="test")

        assert outbound_rows(con) == [
            ("test", "example.com", "/a", 200, 4, False),
            ("test", "example.com", "/a", 200, 4, True),
        ]

    def test_writes_one_row_when_retries_end_in_an_error(
        self, config: Config, con: duckdb.DuckDBPyConnection
    ):
        client, _ = setup(config, statuses(503, 503, 503, 503), con=con)

        with pytest.raises(fetch.Refused):
            client.get("https://example.com/a", source="test")

        assert outbound_rows(con) == [("test", "example.com", "/a", 503, 0, False)]

    def test_writes_one_row_per_hop_when_server_redirects(
        self, config: Config, con: duckdb.DuckDBPyConnection
    ):
        client, _ = setup(config, redirects({"/a": "https://other.example/b"}), con=con)

        client.get("https://example.com/a", source="test")

        assert outbound_rows(con) == [
            ("test", "example.com", "/a", 302, 0, False),
            ("test", "other.example", "/b", 200, 5, False),
        ]

    def test_writes_status_0_row_when_network_fails_after_retries(
        self, config: Config, con: duckdb.DuckDBPyConnection
    ):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        client, _ = setup(config, handler, con=con)

        with pytest.raises(fetch.Refused):
            client.get("https://example.com/a", source="test")

        assert outbound_rows(con) == [("test", "example.com", "/a", 0, 0, False)]

    def test_log_writes_the_given_row_when_called_directly(
        self, config: Config, con: duckdb.DuckDBPyConnection
    ):
        client, _ = setup(config, con=con)

        client.log(source="yf", host="query1.test", path="/v8", status=200, size=9, cache_hit=False)

        assert outbound_rows(con) == [("yf", "query1.test", "/v8", 200, 9, False)]


class TestValidate:
    def test_raises_bad_body_and_caches_nothing_when_validate_fails(self, config: Config):
        client, fakes = setup(config, lambda request: httpx.Response(200, content=b"<html>"))

        for _ in range(2):
            with pytest.raises(fetch.BadBody, match=r"example\.com/a"):
                client.get("https://example.com/a", source="test", validate=json.loads)

        assert len(fakes.requests) == 2
        assert list(cache_files(client.cfg)) == []

    def test_caches_body_when_validate_passes(self, config: Config):
        client, fakes = setup(config, lambda request: httpx.Response(200, content=b'{"a": 1}'))

        client.get("https://example.com/a", source="test", validate=json.loads)
        again = client.get("https://example.com/a", source="test", validate=json.loads)

        assert again.cache_hit is True
        assert len(fakes.requests) == 1


class TestMessages:
    def test_redact_strips_userinfo_and_secret_params_when_url_has_both(self):
        url = httpx.URL("https://user:pw@example.com/a?key=K&id=1")

        assert str(fetch.redact(url, ["key"])) == "https://example.com/a?id=1"

    def test_offline_miss_names_the_config_key_when_raised(self, config: Config):
        client, _ = setup(config, offline=True)

        with pytest.raises(fetch.OfflineMiss, match=r"fetch\.offline"):
            client.get("https://example.com/a", source="test")

    @pytest.mark.parametrize(
        ("url", "reason"), [("ftp://x/a", "scheme 'ftp'"), ("https:///a", "no host")]
    )
    def test_refusal_names_the_problem_when_url_is_not_allowed(
        self, config: Config, url: str, reason: str
    ):
        client, _ = setup(config)

        with pytest.raises(fetch.Refused, match=reason):
            client.get(url, source="test")

    def test_refusal_hides_user_info_and_query_when_url_does_not_parse(self, config: Config):
        client, _ = setup(config)

        with pytest.raises(fetch.Refused) as caught:
            client.get("http://user:pw@[::1?key=K1", source="test", secret_params=("key",))

        assert not any(secret in str(caught.value) for secret in ("user", "pw", "K1"))


class TestPost:
    @pytest.mark.parametrize("url", INVALID_URLS)
    def test_refuses_without_request_when_post_url_is_invalid(self, config: Config, url: str):
        client, fakes = setup(config)

        with pytest.raises(fetch.Refused):
            client.post(url, source="s", json={"q": "a"})

        assert fakes.requests == []

    def test_sends_again_when_post_body_differs(self, config: Config):
        client, fakes = setup(config)

        client.post("https://example.com/search", source="s", json={"q": "a"})
        client.post("https://example.com/search", source="s", json={"q": "b"})
        repeat = client.post("https://example.com/search", source="s", json={"q": "a"})

        assert len(fakes.requests) == 2
        assert repeat.cache_hit is True
        assert fakes.requests[0].method == "POST"
        assert fakes.requests[0].content == b'{"q":"a"}'

    def test_secret_header_stays_out_of_key_and_log_when_named_secret(
        self, config: Config, con: duckdb.DuckDBPyConnection
    ):
        client, fakes = setup(config, con=con)

        for token in ("T1", "T2"):
            client.post(
                "https://example.com/search",
                source="s",
                json={"q": "a"},
                headers={"X-Key": token},
                secret_headers=("x-key",),
            )

        assert len(fakes.requests) == 1
        assert fakes.requests[0].headers["X-Key"] == "T1"
        assert all("T1" not in str(value) for row in outbound_rows(con) for value in row)

    def test_raises_offline_miss_when_post_is_offline_and_not_cached(self, config: Config):
        client, fakes = setup(config, offline=True)

        with pytest.raises(fetch.OfflineMiss):
            client.post("https://example.com/search", source="s", json={"q": "a"})

        assert fakes.requests == []
