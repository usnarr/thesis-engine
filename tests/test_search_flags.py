from typing import Any

import duckdb
import pytest

from thesischeck import llm, search, store
from thesischeck.filings import Document
from thesischeck.passages import Passage

CLOUD_MODEL = "fake/cloud-embed"

# Each case holds the private flag of the document, then that of its passage.
PRIVATE_SIDES = [
    pytest.param(True, False, id="only-the-document"),
    pytest.param(False, True, id="only-the-passage"),
]


def add(
    con: duckdb.DuckDBPyConnection, filing: Document, document: dict[str, Any], passage: Passage
) -> None:
    stored = filing.model_copy(update=document)
    row = {**stored.model_dump(), "fetched_at": store.naive_utc(stored.fetched_at)}
    store.insert_row(con, "documents", row)
    store.insert_row(con, "passages", passage.model_dump())


@pytest.fixture
def passage(filing: Document) -> Passage:
    return Passage(
        passage_id=f"{filing.doc_id}#00000",
        ticker=filing.ticker,
        doc_id=filing.doc_id,
        doc_type=filing.doc_type,
        section="item_7",
        seq=0,
        text="chips quokka",
        offset=0,
        is_table=False,
        known_at=filing.known_at,
        private=False,
    )


class TestIndex:
    @pytest.mark.parametrize(("in_document", "in_passage"), PRIVATE_SIDES)
    def test_sends_no_text_to_a_cloud_model_when_one_side_is_private(
        self,
        session,
        con,
        filing,
        passage,
        monkeypatch: pytest.MonkeyPatch,
        in_document: bool,
        in_passage: bool,
    ):
        sent: list[str] = []
        complete = llm.complete_embedding

        def record(model: str, texts: list[str], timeout_s: float):
            sent.extend(texts)
            return complete(model, texts, timeout_s)

        monkeypatch.setattr(llm, "complete_embedding", record)
        models = session.config.models.model_copy(update={"embed": CLOUD_MODEL})
        config = session.config.model_copy(update={"models": models})
        cloud = session.model_copy(update={"config": config})
        add(
            con,
            filing,
            {"private": in_document},
            passage.model_copy(update={"private": in_passage}),
        )

        assert search.index(cloud, filing.doc_id) == 0
        assert sent == []

    @pytest.mark.parametrize(("in_document", "in_passage"), PRIVATE_SIDES)
    def test_marks_the_text_as_private_when_one_side_is_private(
        self,
        session,
        con,
        filing,
        passage,
        monkeypatch: pytest.MonkeyPatch,
        in_document: bool,
        in_passage: bool,
    ):
        flags: list[bool] = []
        embed = llm.embed

        def record(session: llm.Session, texts: list[str], *args: Any, private: bool = False):
            flags.append(private)
            return embed(session, texts, *args, private=private)

        monkeypatch.setattr(llm, "embed", record)
        add(
            con,
            filing,
            {"private": in_document},
            passage.model_copy(update={"private": in_passage}),
        )

        assert search.index(session, filing.doc_id) == 1
        assert flags == [True]


class TestHit:
    def test_carries_the_flags_that_hid_it_when_the_document_is_stricter(
        self, con, filing, passage
    ):
        later = filing.known_at.replace(year=filing.known_at.year + 1)
        add(con, filing, {"private": True, "known_at": later}, passage)

        [hit] = search.find_text(con, "chips", include_private=True)

        assert hit.passage.private is True
        assert hit.passage.known_at == later

    def test_carries_its_own_flags_when_the_passage_is_stricter(self, con, filing, passage):
        later = filing.known_at.replace(year=filing.known_at.year + 1)
        add(con, filing, {}, passage.model_copy(update={"private": True, "known_at": later}))

        [hit] = search.find_text(con, "chips", include_private=True)

        assert hit.passage.private is True
        assert hit.passage.known_at == later


class TestBlankQuery:
    @pytest.mark.parametrize("name", ["doc_types", "sections"])
    def test_find_refuses_a_plain_string_filter_when_the_query_is_blank(self, session, name: str):
        filters: dict[str, Any] = {name: "item_7"}

        with pytest.raises(TypeError, match=name):
            search.find(session, "  ", **filters)
