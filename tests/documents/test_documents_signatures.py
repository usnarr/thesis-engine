import inspect
from collections.abc import Callable
from typing import Any, get_type_hints

import duckdb
import pytest

from .contract import MODULES, get_names, load

SIGNATURES = {
    "quotes.normalise": "(text: str) -> str",
    "quotes.find_quote": "(quote: str, source: str) -> tuple[int, int] | None",
    "quotes.find_numbers": "(text: str) -> list[NumberToken]",
    "quotes.match_number": (
        "(claim: NumberClaim, tokens: Sequence[NumberToken]) -> NumberToken | QuoteReason"
    ),
    "quotes.check_quote": (
        "(quote: str, source: str, numbers: Sequence[NumberClaim] = (), "
        "stated: Sequence[str] = (), min_chars: int = 20) -> QuoteCheck"
    ),
    "quotes.contains_term": "(term: str, text: str) -> bool",
    "filings.fetch": (
        "(con: Con, client: Client, ticker: str, "
        "forms: Sequence[str] = ('10-K', '10-Q', '8-K'), limit: int = 2, "
        "since: date | None = None) -> list[Document]"
    ),
    "filings.add_document": (
        "(con: Con, cfg: Config, path: Path, ticker: str, title: str | None = None, "
        "known_at: date | None = None, private: bool = True) -> Document"
    ),
    "filings.get_documents": (
        "(con: Con, ticker: str, doc_types: Sequence[str] | None = None, "
        "since: date | None = None, until: date | None = None, "
        "include_private: bool = False) -> list[Document]"
    ),
    "filings.get_document": "(con: Con, doc_id: str) -> Document | None",
    "filings.delete_document": "(con: Con, cfg: Config, doc_id: str) -> None",
    "passages.clean": "(raw: bytes, media_type: str) -> str",
    "passages.split": "(document: Document, text: str, max_chars: int = 1500) -> list[Passage]",
    "passages.get_passages": (
        "(con: Con, doc_id: str, sections: Sequence[str] | None = None) -> list[Passage]"
    ),
    "passages.get_passage": "(con: Con, passage_id: str) -> Passage | None",
    "search.find": (
        "(session: Session, query: str, ticker: str | None = None, "
        "doc_types: Sequence[str] | None = None, sections: Sequence[str] | None = None, "
        "as_of: date | None = None, limit: int = 10, "
        "mode: Literal['hybrid', 'text', 'vector'] = 'hybrid', "
        "include_private: bool = False) -> list[SearchHit]"
    ),
    "search.index": "(session: Session, doc_id: str) -> int",
    "digest.digest": (
        "(session: Session, ticker: str, doc_ids: Sequence[str] | None = None) -> DigestResult"
    ),
    "digest.extract": "(session: Session, passage: Passage) -> list[NoteDraft]",
    "digest.verify": (
        "(draft: NoteDraft, passage: Passage, model: str, prompt_version: str, "
        "min_chars: int = 20) -> Note | Drop"
    ),
    "digest.compare_facts": "(con: Con, ticker: str) -> int",
    "digest.get_notes": (
        "(con: Con, ticker: str, kinds: Sequence[NoteKind] | None = None, "
        "metric: str | None = None, fiscal_year: int | None = None, "
        "as_of: date | None = None, doc_id: str | None = None, "
        "include_private: bool = False, limit: int = 100, offset: int = 0) -> list[Note]"
    ),
    "digest.get_note": "(con: Con, note_id: str) -> Note | None",
    "digest.get_value": "(note: Note) -> float | None",
    "digest.count_drops": (
        "(con: Con, ticker: str | None = None, doc_id: str | None = None) -> dict[str, int]"
    ),
    "risks.diff": (
        "(current: Sequence[Passage], prior: Sequence[Passage], threshold: float = 0.8) "
        "-> list[RiskChange]"
    ),
}


def get_function(path: str) -> Callable[..., Any]:
    module, name = path.split(".")
    return getattr(load(module), name)


def make_function(signature: str, names: dict[str, Any]) -> Callable[..., Any]:
    scope = dict(names)
    exec(f"def expected{signature}: ...", scope)
    return scope["expected"]


def read_hints(func: Callable[..., Any], names: dict[str, Any]) -> dict[str, Any]:
    # A name that a module imports only for type checking is absent from its globals.
    modules = {name: load(name) for name in MODULES}
    return get_type_hints(func, localns={**modules, **names})


def read_parameters(func: Callable[..., Any]) -> list[tuple[str, Any, Any]]:
    return [(p.name, p.kind, p.default) for p in inspect.signature(func).parameters.values()]


@pytest.mark.parametrize(("path", "signature"), SIGNATURES.items(), ids=list(SIGNATURES))
def test_signature_matches_the_contract_when_inspected(path: str, signature: str):
    names = get_names()
    func, expected = get_function(path), make_function(signature, names)

    assert read_parameters(func) == read_parameters(expected)
    assert read_hints(func, names) == get_type_hints(expected)


def test_text_search_needs_no_session_when_inspected():
    func = get_function("search.find_text")
    parameters = inspect.signature(func).parameters

    assert next(iter(parameters)) == "con"
    assert read_hints(func, get_names())["con"] is duckdb.DuckDBPyConnection
    assert "session" not in parameters


def test_text_search_leaves_private_text_out_when_caller_does_not_ask():
    parameters = inspect.signature(get_function("search.find_text")).parameters

    assert parameters["include_private"].default is False
