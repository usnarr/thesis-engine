"""A fake web for the real `fetch.Client`: fixed pages by URL, a fake clock and a fake sleep."""

import datetime as dt
from collections.abc import Callable, Sequence

import duckdb
import httpx

from thesischeck import edgar, fetch
from thesischeck.config import Config

START = dt.datetime(2026, 1, 5, 12, 0, tzinfo=dt.UTC)
USER_AGENT = "thesischeck tests test@example.com"
DAY_SECONDS = 86_400.0

Page = bytes | Callable[[httpx.Request], bytes | httpx.Response]


def get_facts_url(cik: str) -> str:
    return edgar.FACTS_URL.format(cik=edgar.pad_cik(cik))


def get_submissions_url(cik: str) -> str:
    return edgar.SUBMISSIONS_URL.format(cik=edgar.pad_cik(cik))


class Web:
    """Answer 200 with the page for a URL without its query, else 404. Record every request.

    A page is the body, or a function that returns the body or the response for the request.
    """

    def __init__(self) -> None:
        self.pages: dict[str, Page] = {}
        self.requests: list[httpx.Request] = []
        self.t = 0.0
        self.clients: list[fetch.Client] = []

    def clock(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds

    def now(self) -> dt.datetime:
        return START + dt.timedelta(seconds=self.t)

    def pass_days(self, days: float) -> None:
        self.t += days * DAY_SECONDS

    def resolve(self, host: str) -> Sequence[str]:
        return ["93.184.216.34"]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = request.url
        page = self.pages.get(f"{url.scheme}://{url.host}{url.path}")
        if page is None:
            return httpx.Response(404)
        answer = page if isinstance(page, bytes) else page(request)
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, content=answer)

    def list_urls(self) -> list[str]:
        return [f"{r.url.scheme}://{r.url.host}{r.url.path}" for r in self.requests]

    def connect(
        self,
        cfg: Config,
        con: duckdb.DuckDBPyConnection | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> fetch.Client:
        """Return an online client with an EDGAR user agent. It stands in for `fetch.connect`."""
        online = cfg.model_copy(
            update={
                "fetch": cfg.fetch.model_copy(update={"offline": False}),
                "edgar": cfg.edgar.model_copy(update={"user_agent": USER_AGENT}),
            }
        )
        client = fetch.Client(
            online,
            con,
            transport=httpx.MockTransport(self.handle),
            clock=self.clock,
            sleep=self.sleep,
            resolve=self.resolve,
            now=self.now,
        )
        self.clients.append(client)
        return client

    def close(self) -> None:
        for client in self.clients:
            client.close()
