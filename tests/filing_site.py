"""A hand-made SEC site for the filing recorder, and the harness that runs the recorder on it."""

import dataclasses
import datetime as dt
import gzip
import html
import importlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import duckdb
import httpx
import pytest
from pydantic import BaseModel, ConfigDict, TypeAdapter
from rows import make_sec_list
from web import Web, get_submissions_url

from thesischeck import companies, fetch
from thesischeck.config import CONFIG_ENV, Config
from thesischeck.demo import fake_models

SCRIPT = Path(__file__).resolve().parent / "fixtures" / "record_filings.py"
MANIFEST = "manifest.json"
CIKS = {"NVDA": "1045810", "MSFT": "789019", "INTC": "50863"}
# A filing agent files for MSFT here, so the accession prefix is not the CIK of the company.
PREFIXES = {"NVDA": "0001045810", "MSFT": "0001193125", "INTC": "0000050863"}
# Joined here, so that the repo holds no address.
EMAIL = "@".join(("recorder.test", "example.com"))
AGENT = f"Recorder Test {EMAIL}"
RATE_PER_S = 4


class Entry(BaseModel):
    """One manifest entry. An unknown key fails, so no request detail can enter the manifest."""

    model_config = ConfigDict(extra="forbid")

    ticker: Literal["NVDA", "MSFT", "INTC"]
    form: Literal["10-K", "10-Q", "8-K"] | None
    doc_type: str
    path: str
    url: str
    sha256: str
    filed: dt.date | None


def read_manifest(root: Path) -> list[Entry]:
    return TypeAdapter(list[Entry]).validate_json((root / MANIFEST).read_bytes())


def list_files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


@dataclasses.dataclass(frozen=True)
class Filing:
    ticker: str
    form: str
    filed: str
    seq: int
    items: str = ""

    @property
    def accession(self) -> str:
        return f"{PREFIXES[self.ticker]}-{self.filed[2:4]}-{self.seq:06d}"

    @property
    def document(self) -> str:
        return f"doc{self.seq}.htm"

    @property
    def folder(self) -> str:
        cik = CIKS[self.ticker]
        return f"https://www.sec.gov/Archives/edgar/data/{cik}/{self.accession.replace('-', '')}"

    @property
    def url(self) -> str:
        return f"{self.folder}/{self.document}"

    @property
    def index_url(self) -> str:
        return f"{self.folder}/{self.accession}-index.htm"


@dataclasses.dataclass(frozen=True)
class Exhibit:
    doc_type: str
    name: str
    description: str


OTHER_EXHIBITS = [
    Exhibit("EX-10.1", "agreement.htm", "EX-10.1"),
    Exhibit("GRAPHIC", "logo.jpg", "GRAPHIC"),
    Exhibit("EX-101.SCH", "schema.xsd", "XBRL TAXONOMY EXTENSION SCHEMA"),
]


def make_history(ticker: str) -> list[Filing]:
    """Return the filings of `ticker`, the newest first, with a decoy above each wanted one."""
    rows = [
        ("10-K/A", "2025-12-20", ""),
        ("8-K", "2025-12-10", "5.02,9.01"),
        ("8-K/A", "2025-12-05", "2.02,9.01"),
        ("NT 10-K", "2025-12-01", ""),
        ("10-K", "2025-11-25", ""),
        ("8-K", "2025-11-24", "2.02,9.01"),
        ("10-Q/A", "2025-10-20", ""),
        ("10-Q", "2025-08-27", ""),
        ("8-K", "2025-08-26", "2.02,9.01"),
        ("10-Q", "2025-05-28", ""),
        ("10-K", "2024-11-26", ""),
        ("10-K", "2023-11-28", ""),
    ]
    count = len(rows)
    return [
        Filing(ticker, form, filed, count - index, items)
        for index, (form, filed, items) in enumerate(rows)
    ]


WANTED = {
    ("10-K", "2025-11-25"),
    ("10-K", "2024-11-26"),
    ("10-Q", "2025-08-27"),
    ("8-K", "2025-11-24"),
}


class Site:
    """The listings and documents of the three companies. Change a field, then call `publish`."""

    def __init__(self, web: Web) -> None:
        self.web = web
        self.history = {ticker: make_history(ticker) for ticker in CIKS}
        self.exhibits = {
            "NVDA": [
                Exhibit("EX-99.1", "release.htm", "EX-99.1"),
                Exhibit("EX-99.2", "commentary.htm", "CFO COMMENTARY"),
            ],
            "MSFT": [Exhibit("EX-99.1", "release.htm", "PRESS RELEASE")],
            "INTC": [Exhibit("EX-99", "release.htm", "EX-99")],
        }

    def publish(self) -> None:
        rows = [(ticker, cik, f"{ticker} Corp") for ticker, cik in CIKS.items()]
        self.web.pages[companies.SEC_TICKERS_URL] = make_sec_list(rows)
        for ticker, filings in self.history.items():
            self.web.pages[get_submissions_url(CIKS[ticker])] = make_listing(ticker, filings)
            for filing in filings:
                self.web.pages[filing.url] = make_body(filing.url)
                if not filing.form.startswith("8-K"):
                    continue
                exhibits = [*OTHER_EXHIBITS, *self.exhibits[ticker]]
                self.web.pages[filing.index_url] = make_index(filing, exhibits)
                for exhibit in exhibits:
                    url = f"{filing.folder}/{exhibit.name}"
                    self.web.pages[url] = make_body(url)

    def get_wanted(self, ticker: str, form: str) -> list[Filing]:
        return [f for f in self.history[ticker] if f.form == form and (form, f.filed) in WANTED]

    def drop(self, ticker: str, form: str) -> None:
        """Remove the filings of `form`, but keep the newest 10-K and the 8-K without results."""
        kept = self.get_wanted(ticker, "10-K")[0]
        self.history[ticker] = [
            f for f in self.history[ticker] if f.form != form or f == kept or f.items == "5.02,9.01"
        ]


def make_listing(ticker: str, filings: Sequence[Filing]) -> bytes:
    recent = {
        "accessionNumber": [f.accession for f in filings],
        "filingDate": [f.filed for f in filings],
        "reportDate": [f.filed for f in filings],
        "form": [f.form for f in filings],
        "items": [f.items for f in filings],
        "primaryDocument": [f.document for f in filings],
        "primaryDocDescription": [f.form for f in filings],
    }
    document = {
        "cik": CIKS[ticker],
        "name": f"{ticker} Corp",
        "tickers": [ticker],
        "filings": {"recent": recent, "files": []},
    }
    return json.dumps(document).encode()


def make_index(filing: Filing, exhibits: Sequence[Exhibit]) -> bytes:
    folder = httpx.URL(filing.folder).path
    rows = [(filing.form, f"/ix?doc={folder}/{filing.document}", filing.document, filing.form)]
    rows += [(e.description, f"{folder}/{e.name}", e.name, e.doc_type) for e in exhibits]
    cells = "\n".join(
        f'<tr><td scope="row">{seq}</td><td scope="row">{html.escape(description)}</td>'
        f'<td scope="row"><a href="{href}">{name}</a></td>'
        f'<td scope="row">{doc_type}</td><td scope="row">1000</td></tr>'
        for seq, (description, href, name, doc_type) in enumerate(rows, start=1)
    )
    return (
        "<html><body><div>Form 8-K</div>\n"
        '<table class="tableFile" summary="Document Format Files">\n'
        "<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>\n"
        f"{cells}\n</table></body></html>\n"
    ).encode()


def make_body(url: str) -> bytes:
    """Return a page that a decode, a newline change or a strip would alter."""
    forms = {f.url: f"Form {f.form}" for ticker in CIKS for f in make_history(ticker)}
    words = f"{forms.get(url, 'Exhibit')}: NVIDIA, Microsoft and Intel had revenue of $1 billion"
    return f"<html><body>{url} {words}\r\n".encode() + b"caf\xe9 \x92s</body></html>\r\n\n"


class Harness:
    """Run the recorder against a `Site`, with a config file and an output folder of its own."""

    def __init__(self, folder: Path, web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
        self.web = web
        self.site = Site(web)
        self.site.publish()
        self.root = folder / "filings"
        self.starts: list[float] = []
        self._monkeypatch = monkeypatch
        self._config = folder / "recorder.toml"
        self.write_config(AGENT)
        monkeypatch.setenv(CONFIG_ENV, str(self._config))
        monkeypatch.setattr(fetch, "connect", self._connect)

    def write_config(self, agent: str | None) -> None:
        write_config(self._config, agent)

    def run(self) -> int:
        module = importlib.import_module("fixtures.record_filings")
        self._monkeypatch.setattr(module, "FILINGS_DIR", self.root)
        return module.main()

    def read_bodies(self) -> dict[str, bytes]:
        """Return the decompressed bytes of each written file except the manifest, by path."""
        names = [name for name in list_files(self.root) if name != MANIFEST]
        return {name: gzip.decompress((self.root / name).read_bytes()) for name in names}

    def _connect(
        self,
        cfg: Config,
        con: duckdb.DuckDBPyConnection | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> fetch.Client:
        # `Web.connect` sets its own user agent. These tests need the one of the config file.
        client = fetch.Client(
            cfg,
            con,
            transport=httpx.MockTransport(self._handle),
            clock=self.web.clock,
            sleep=self.web.sleep,
            resolve=self.web.resolve,
            now=self.web.now,
        )
        self.web.clients.append(client)
        return client

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.starts.append(self.web.t)
        return self.web.handle(request)


def write_config(path: Path, agent: str | None) -> None:
    lines = ['store_path = "store.duckdb"', 'cache_path = "cache"', "[models]"]
    lines += [f"{role} = {json.dumps(name)}" for role, name in fake_models()]
    lines += ["[edgar]", f"rate_per_s = {RATE_PER_S}"]
    if agent is not None:
        lines.append(f"user_agent = {json.dumps(agent)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
