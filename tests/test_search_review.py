import datetime as dt
import shutil
from typing import Any, Literal

import duckdb
import pytest

from thesischeck import llm, search, store
from thesischeck.filings import Document
from thesischeck.passages import Passage

MODEL = "fake/embed"
OLD_SIZE = 13
DAY = dt.date(2026, 2, 20)

each_vector_mode = pytest.mark.parametrize("mode", ["vector", "hybrid"])

# Each case holds the filter of the search and the passage values that this filter hides.
HIDDEN_CASES = [
    pytest.param({"ticker": "TEST"}, {"ticker": "OTHER"}, id="other-ticker"),
    pytest.param({"doc_types": ["10-K"]}, {"doc_type": "8-K"}, id="other-doc-type"),
    pytest.param({"sections": ["item_7"]}, {"section": "item_1a"}, id="other-section"),
    pytest.param({"as_of": DAY}, {"known_at": DAY + dt.timedelta(days=1)}, id="later-filing"),
    pytest.param({}, {"private": True}, id="private"),
]


def add_passage(
    con: duckdb.DuckDBPyConnection,
    filing: Document,
    seq: int,
    text: str,
    vector: list[float] | None = None,
    **changes: Any,
) -> str:
    values = {
        "passage_id": f"{filing.doc_id}#{seq:05d}",
        "ticker": filing.ticker,
        "doc_id": filing.doc_id,
        "doc_type": filing.doc_type,
        "section": "item_7",
        "seq": seq,
        "text": text,
        "offset": 0,
        "is_table": False,
        "known_at": filing.known_at,
        "private": filing.private,
    }
    passage = Passage.model_validate({**values, **changes})
    store.insert_row(con, "passages", passage.model_dump())
    if vector is not None:
        row = {
            "passage_id": passage.passage_id,
            "model": MODEL,
            "vector": vector,
            "created_at": dt.datetime(2026, 2, 21, 9, 30),
        }
        store.insert_row(con, "passage_vectors", row)
    return passage.passage_id


@pytest.fixture
def stored_filing(con: duckdb.DuckDBPyConnection, filing: Document) -> Document:
    row = {**filing.model_dump(), "fetched_at": store.naive_utc(filing.fetched_at)}
    store.insert_row(con, "documents", row)
    return filing


class TestHiddenVectors:
    @each_vector_mode
    @pytest.mark.parametrize(("filters", "hidden"), HIDDEN_CASES)
    def test_hits_stay_equal_when_a_hidden_vector_has_another_length(
        self,
        session,
        con,
        stored_filing,
        mode: Literal["vector", "hybrid"],
        filters: dict[str, Any],
        hidden: dict[str, Any],
    ):
        for seq, text in enumerate(["chips one", "chips two"]):
            add_passage(con, stored_filing, seq, text, llm.fake_vector(text))
        before = search.find(session, "chips", mode=mode, **filters)

        add_passage(con, stored_filing, 2, "chips three", [0.5] * OLD_SIZE, **hidden)

        assert len(before) == 2
        assert search.find(session, "chips", mode=mode, **filters) == before


class TestModelWithAnotherLength:
    @pytest.fixture
    def changed_model(
        self, session, con, stored_filing, monkeypatch: pytest.MonkeyPatch
    ) -> Document:
        """Index with vectors of `OLD_SIZE` numbers, then let the model give its usual length."""
        add_passage(con, stored_filing, 0, "chips one")
        with monkeypatch.context() as patch:
            patch.setattr(llm, "fake_vector", lambda text: [0.5] * OLD_SIZE)
            search.index(session, stored_filing.doc_id)
        return stored_filing

    def test_error_names_both_lengths_and_both_stores(self, session, changed_model):
        with pytest.raises(ValueError) as caught:
            search.find(session, "chips", mode="vector")

        message = str(caught.value)
        for part in (MODEL, str(OLD_SIZE), str(llm.FAKE_EMBED_DIM), "passage_vectors"):
            assert part in message
        assert f'"{llm.CACHE_FOLDER}" folder under cache_path' in message
        assert str(session.config.cache_path) not in message

    def test_search_works_when_the_advice_of_the_error_is_followed(
        self, session, con, changed_model
    ):
        con.execute("DELETE FROM passage_vectors WHERE model = ?", [MODEL])
        shutil.rmtree(session.config.cache_path / llm.CACHE_FOLDER)
        search.index(session, changed_model.doc_id)

        assert len(search.find(session, "chips", mode="vector")) == 1


class TestPassageWithoutDocument:
    @pytest.mark.parametrize("mode", ["text", "vector", "hybrid"])
    def test_takes_no_rank_when_its_document_is_missing(
        self, session, con, stored_filing, mode: Literal["text", "vector", "hybrid"]
    ):
        query = llm.fake_vector("chips")
        add_passage(con, stored_filing, 0, "chips", query, passage_id="0", doc_id="missing")
        expected = add_passage(con, stored_filing, 1, "chips and other words", query)

        hits = search.find(session, "chips", mode=mode, limit=1)

        assert [hit.passage.passage_id for hit in hits] == [expected]
        assert {hits[0].text_rank, hits[0].vector_rank} <= {1, None}
