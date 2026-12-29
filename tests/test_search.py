import datetime as dt
import inspect
import json
import math
from collections.abc import Callable, Sequence
from typing import Any, Literal, NamedTuple

import duckdb
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from thesischeck import llm, search, store
from thesischeck.filings import Document
from thesischeck.passages import Passage

Mode = Literal["hybrid", "text", "vector"]
Vector = list[float]

MODES: tuple[Mode, ...] = ("text", "vector", "hybrid")
VECTOR_MODES: tuple[Mode, ...] = ("vector", "hybrid")
MODEL = "fake/embed"
CLOUD_MODEL = "fake/cloud-embed"
DAY = dt.date(2026, 2, 20)
DAY_BEFORE = dt.date(2026, 2, 19)
DAY_AFTER = dt.date(2026, 2, 21)
QUERY = "chips tariff"

each_mode = pytest.mark.parametrize("mode", MODES)
each_vector_mode = pytest.mark.parametrize("mode", VECTOR_MODES)


class EmbedCall(NamedTuple):
    model: str
    texts: list[str]


class EmbedDown(RuntimeError):
    pass


AddDocument = Callable[..., list[Passage]]


@pytest.fixture
def add(con: duckdb.DuckDBPyConnection, filing: Document) -> AddDocument:
    """Store a copy of `filing` with one passage per text, and `vector` for each passage."""

    def add_document(
        doc_id: str,
        *texts: str,
        section: str = "item_7",
        vector: Vector | None = None,
        **changes: Any,
    ) -> list[Passage]:
        document = filing.model_copy(update={"doc_id": doc_id, **changes})
        passages = [
            Passage(
                passage_id=f"{doc_id}#{seq:05d}",
                ticker=document.ticker,
                doc_id=doc_id,
                doc_type=document.doc_type,
                section=section,
                seq=seq,
                text=text,
                offset=0,
                is_table=False,
                known_at=document.known_at,
                private=document.private,
            )
            for seq, text in enumerate(texts)
        ]
        store_document(con, document, passages)
        if vector is not None:
            for passage in passages:
                add_vector(con, passage.passage_id, vector)
        return passages

    return add_document


@pytest.fixture
def embeds(monkeypatch: pytest.MonkeyPatch) -> list[EmbedCall]:
    """Record each call that would reach an embed provider."""
    calls: list[EmbedCall] = []
    complete = llm.complete_embedding

    def record(model: str, texts: list[str], timeout_s: float) -> tuple[list[Vector], llm.Reply]:
        calls.append(EmbedCall(model, list(texts)))
        return complete(model, texts, timeout_s)

    monkeypatch.setattr(llm, "complete_embedding", record)
    return calls


@pytest.fixture
def broken_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(model: str, texts: list[str], timeout_s: float) -> tuple[list[Vector], llm.Reply]:
        raise EmbedDown(model)

    monkeypatch.setattr(llm, "complete_embedding", fail)


def store_document(
    con: duckdb.DuckDBPyConnection, document: Document, passages: Sequence[Passage]
) -> None:
    row = document.model_dump()
    row["fetched_at"] = store.naive_utc(document.fetched_at)
    store.insert_row(con, "documents", row)
    for passage in passages:
        store.insert_row(con, "passages", passage.model_dump())


def add_vector(
    con: duckdb.DuckDBPyConnection, passage_id: str, vector: Vector, model: str = MODEL
) -> None:
    row = {
        "passage_id": passage_id,
        "model": model,
        "vector": vector,
        "created_at": dt.datetime(2026, 2, 21, 9, 30),
    }
    store.insert_row(con, "passage_vectors", row)


def set_embed(
    session: llm.Session, model: str, privacy_mode: Literal["cloud", "local"] = "cloud"
) -> llm.Session:
    models = session.config.models.model_copy(update={"embed": model})
    config = session.config.model_copy(update={"models": models, "privacy_mode": privacy_mode})
    return session.model_copy(update={"config": config})


def get_vector(text: str, model: str = MODEL) -> Vector:
    [vector], _ = llm.complete_embedding(model, [text], 1.0)
    return vector


def tilt(vector: Vector, amount: float, scale: float = 1.0) -> Vector:
    """Turn `vector` away from itself. The angle grows with `amount` from 0 to 1."""
    return [
        scale * value * (1 + amount if place % 2 else 1 - amount)
        for place, value in enumerate(vector)
    ]


def get_cosine(left: Vector, right: Vector) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return dot / (math.hypot(*left) * math.hypot(*right))


def list_ids(hits: list[search.SearchHit]) -> list[str]:
    return [hit.passage.passage_id for hit in hits]


def list_docs(hits: list[search.SearchHit]) -> list[str]:
    return [hit.passage.doc_id for hit in hits]


def count_embed_rows(con: duckdb.DuckDBPyConnection) -> int:
    """Count the calls of `llm.embed`, with those that the cache answers."""
    [row] = store.fetch_dicts(con, "SELECT count(*) AS n FROM llm_calls WHERE role = 'embed'", [])
    return row["n"]


def read_vectors(con: duckdb.DuckDBPyConnection, model: str = MODEL) -> dict[str, Vector]:
    rows = store.fetch_dicts(
        con, "SELECT passage_id, vector FROM passage_vectors WHERE model = ?", [model]
    )
    return {row["passage_id"]: list(row["vector"]) for row in rows}


def read_tables(con: duckdb.DuckDBPyConnection) -> dict[str, list[dict]]:
    return {
        table: store.fetch_dicts(con, f"SELECT * FROM {table} ORDER BY ALL", [])
        for table in ("documents", "passages", "passage_vectors")
    }


FILTER_CASES = [
    pytest.param({}, {"base", "risk", "news", "other", "later"}, id="no-filter"),
    pytest.param(
        {"ticker": None, "doc_types": None, "sections": None, "as_of": None},
        {"base", "risk", "news", "other", "later"},
        id="none-is-no-filter",
    ),
    pytest.param({"ticker": "TEST"}, {"base", "risk", "news", "later"}, id="ticker"),
    pytest.param({"ticker": " test\t"}, {"base", "risk", "news", "later"}, id="ticker-loose"),
    pytest.param({"ticker": "TES"}, set(), id="ticker-prefix"),
    pytest.param({"doc_types": ["8-K"]}, {"news"}, id="doc-type"),
    pytest.param(
        {"doc_types": ("8-K", "10-K")},
        {"base", "risk", "news", "other", "later"},
        id="two-doc-types",
    ),
    pytest.param({"doc_types": []}, set(), id="empty-doc-types"),
    pytest.param({"sections": ["item_1a"]}, {"risk"}, id="section"),
    pytest.param({"sections": ("item_1a", "ex_99_1")}, {"risk", "news"}, id="two-sections"),
    pytest.param({"sections": []}, set(), id="empty-sections"),
    pytest.param({"as_of": DAY_BEFORE}, set(), id="as-of-day-before"),
    pytest.param({"as_of": DAY}, {"base", "risk", "news", "other"}, id="as-of-same-day"),
    pytest.param(
        {"as_of": DAY_AFTER}, {"base", "risk", "news", "other", "later"}, id="as-of-day-after"
    ),
    pytest.param(
        {"include_private": True},
        {"base", "risk", "news", "other", "later", "private"},
        id="include-private",
    ),
    pytest.param(
        {
            "ticker": "TEST",
            "doc_types": ["10-K"],
            "sections": ["item_7"],
            "as_of": DAY,
            "include_private": True,
        },
        {"base", "private"},
        id="all-filters",
    ),
]

# Each case holds the filter of the search and the document values that this filter hides.
HIDDEN_CASES = [
    pytest.param({"ticker": "TEST"}, {"ticker": "OTHER"}, id="other-ticker"),
    pytest.param({"doc_types": ["10-K"]}, {"doc_type": "8-K"}, id="other-doc-type"),
    pytest.param({"sections": ["item_7"]}, {"section": "item_1a"}, id="other-section"),
    pytest.param({"as_of": DAY}, {"known_at": DAY_AFTER}, id="later-filing"),
    pytest.param({}, {"private": True}, id="private"),
]


class TestFilters:
    @pytest.fixture
    def library(self, add: AddDocument) -> None:
        vector = get_vector(QUERY)
        add("base", "chips one", vector=vector)
        add("risk", "chips two", vector=vector, section="item_1a")
        add("news", "chips three", vector=vector, section="ex_99_1", doc_type="8-K")
        add("other", "chips four", vector=vector, ticker="OTHER")
        add("later", "chips five", vector=vector, known_at=DAY_AFTER)
        add("private", "chips six", vector=vector, private=True)

    @each_mode
    @pytest.mark.parametrize(("filters", "expected"), FILTER_CASES)
    def test_returns_only_matching_passages_when_filters_are_given(
        self, session, library, mode: Mode, filters: dict[str, Any], expected: set[str]
    ):
        hits = search.find(session, QUERY, mode=mode, **filters)

        assert sorted(list_docs(hits)) == sorted(expected)

    @pytest.mark.parametrize(("filters", "expected"), FILTER_CASES)
    def test_find_text_returns_the_hits_of_text_mode_when_filters_are_given(
        self, session, con, library, filters: dict[str, Any], expected: set[str]
    ):
        hits = search.find_text(con, QUERY, **filters)

        assert sorted(list_docs(hits)) == sorted(expected)
        assert hits == search.find(session, QUERY, mode="text", **filters)

    @each_mode
    @pytest.mark.parametrize(("filters", "hidden"), HIDDEN_CASES)
    def test_filters_before_the_limit_when_hidden_passages_match_better(
        self, session, add, mode: Mode, filters: dict[str, Any], hidden: dict[str, Any]
    ):
        query = get_vector(QUERY)
        for number in range(5):
            add(f"a{number}", "chips tariff", vector=query, **hidden)
        add("visible", "chips and some other words", vector=tilt(query, 0.9))

        hits = search.find(session, QUERY, mode=mode, limit=1, **filters)

        assert list_docs(hits) == ["visible"]

    @each_mode
    @pytest.mark.parametrize(("filters", "hidden"), HIDDEN_CASES)
    def test_hits_stay_equal_when_hidden_passages_are_added(
        self, session, add, mode: Mode, filters: dict[str, Any], hidden: dict[str, Any]
    ):
        query = get_vector(QUERY)
        add("rare", "tariff on goods", vector=tilt(query, 0.2))
        for number in range(3):
            add(f"common{number}", "chips on goods", vector=tilt(query, 0.4 + number / 10))
        for number in range(4):
            add(f"filler{number}", "nothing on goods", vector=tilt(query, 0.8 + number / 100))
        before = search.find(session, QUERY, mode=mode, **filters)

        # With these rows in the word counts, "tariff" is the common word and the order turns.
        for number in range(20):
            add(f"hidden{number:02d}", "tariff on goods", vector=query, **hidden)
        after = search.find(session, QUERY, mode=mode, **filters)

        assert list_docs(before)[:2] == ["rare", "common0"]
        assert after == before


class TestText:
    @pytest.mark.parametrize(
        ("query", "text"),
        [
            pytest.param("CAFE", "Sells to café owners.", id="accent-in-text"),
            pytest.param("CAFÉ", "Sells to cafe owners.", id="accent-in-query"),
            pytest.param("cafe\u0301", "Sells to café owners.", id="combining-accent"),
            pytest.param("ZURICH", "Offices in Zürich.", id="accent-inside-the-word"),
            pytest.param("tariff", "TARIFF costs rose.", id="upper-case-text"),
            pytest.param("H100", "Demand for the h100 rose.", id="letters-and-digits"),
            pytest.param("2026", "Guidance for 2026.", id="digits"),
            pytest.param("43", "Revenue was $43.0 billion.", id="digits-in-an-amount"),
            pytest.param("compute", "Segment | Revenue\nCompute | 30.0", id="table-cell"),
            pytest.param("end", "The high-end/low_end mix.", id="split-at-punctuation"),
            pytest.param("выручка", "Выручка выросла.", id="not-latin"),
        ],
    )
    def test_finds_the_passage_when_it_holds_the_word(self, con, add, query: str, text: str):
        add("other", "Nothing here.")
        add("match", text)

        assert list_docs(search.find_text(con, query)) == ["match"]

    @pytest.mark.parametrize(
        ("query", "text"),
        [
            pytest.param("chip", "Sells chips.", id="part-of-a-word"),
            pytest.param("H10", "Demand for the H100 rose.", id="part-of-a-code"),
            pytest.param("h 100", "Demand for the H100 rose.", id="code-in-two-words"),
            pytest.param("0", "Revenue was 100.", id="part-of-a-number"),
        ],
    )
    def test_finds_nothing_when_the_word_is_only_part_of_a_word(
        self, con, add, query: str, text: str
    ):
        [passage] = add("a", text)

        assert search.find_text(con, query) == []
        assert list_ids(search.find_text(con, passage.text)) == [passage.passage_id]

    def test_returns_passages_with_any_query_word_when_query_has_several(self, con, add):
        add("both", "chips and tariff")
        add("chips", "chips only")
        add("none", "something else")
        add("tariff", "tariff only")

        hits = search.find_text(con, "tariff chips unseen")

        assert list_docs(hits)[0] == "both"
        assert sorted(list_docs(hits)) == ["both", "chips", "tariff"]

    @each_mode
    def test_returns_every_passage_when_all_hold_the_word(self, session, add, mode: Mode):
        for doc_id in ("a", "b", "c"):
            add(doc_id, "chips", vector=get_vector("chips"))

        assert list_docs(search.find(session, "chips", mode=mode)) == ["a", "b", "c"]

    def test_ranks_the_rare_word_first_when_the_common_word_repeats(self, con, add):
        for number in range(4):
            add(f"common{number}", "chips chips chips here")
        for number in range(5):
            add(f"filler{number}", "nothing to see here")
        add("rare", "one tariff is here")

        hits = search.find_text(con, QUERY)

        assert list_docs(hits) == ["rare", "common0", "common1", "common2", "common3"]

    @pytest.mark.parametrize(
        ("better", "worse"),
        [
            pytest.param("chips chips here now", "chips are here now", id="more-often"),
            pytest.param("chips here", "chips here in a much longer passage", id="shorter"),
        ],
    )
    def test_ranks_the_denser_passage_first_when_one_word_matches(
        self, con, add, better: str, worse: str
    ):
        add("a", worse)
        add("b", better)
        for number in range(4):
            add(f"filler{number}", "nothing to see")

        assert list_docs(search.find_text(con, "chips")) == ["b", "a"]

    @pytest.mark.parametrize(
        ("query", "words"),
        [
            pytest.param(
                '"chips" AND (x* OR y) -z; DROP TABLE passages --',
                "chips and x or y z drop table passages",
                id="operators-and-sql",
            ),
            pytest.param("chips' OR '1'='1", "chips or 1 1", id="single-quotes"),
            pytest.param('chips"', "chips", id="double-quote"),
            pytest.param("100%", "100", id="percent"),
            pytest.param("chi%", "chi", id="like-percent"),
            pytest.param("chip_", "chip", id="like-underscore"),
            pytest.param("ch.ps [a-z]+ (", "ch ps a z", id="regex"),
            pytest.param("chips \\ ? $1 {x}", "chips 1 x", id="placeholders"),
        ],
    )
    def test_reads_the_query_as_plain_words_when_it_holds_syntax(
        self, session, con, add, query: str, words: str
    ):
        vector = get_vector("chips")
        add("a", "chips z", "chips or passages", "grew 100 times", "x marks", vector=vector)
        add("b", "chips", "a drop in demand", "growth of 1000", vector=vector)
        tables = read_tables(con)

        hits = {mode: search.find(session, query, mode=mode) for mode in MODES}

        assert hits["text"] == search.find_text(con, words)
        assert hits["text"] == search.find_text(con, query)
        assert len(hits["vector"]) == 7
        assert len(hits["hybrid"]) == 7
        assert read_tables(con) == tables

    @pytest.mark.parametrize("query", ["%", "_", "'", '"', "--", "*", "();"])
    def test_finds_no_text_when_query_holds_no_word(self, con, add, query: str):
        add("a", "100% of chips_and 'more' -- * ();")

        assert search.find_text(con, query) == []
        assert list_docs(search.find_text(con, f"{query} chips")) == ["a"]

    def test_makes_no_embed_call_when_mode_is_text(self, session, con, add, embeds):
        add("a", "chips", vector=get_vector("chips"))
        embeds.clear()

        hits = search.find(session, "chips", mode="text")

        assert list_docs(hits) == ["a"]
        assert embeds == []
        assert count_embed_rows(con) == 0


class TestVector:
    def test_orders_by_cosine_of_the_fake_vectors_when_passages_are_indexed(self, session, add):
        texts = [f"passage number {number}" for number in range(8)]
        passages = add("a", *texts)
        query = get_vector("which passage")
        cosines = {p.passage_id: get_cosine(query, get_vector(p.text)) for p in passages}

        search.index(session, "a")
        hits = search.find(session, "which passage", mode="vector")

        assert list_ids(hits) == sorted(cosines, key=lambda key: -cosines[key])
        assert [hit.vector_rank for hit in hits] == list(range(1, 9))

    def test_ranks_the_passage_first_when_query_equals_its_text(self, session, add):
        passages = add("a", *(f"passage number {number}" for number in range(8)))
        search.index(session, "a")

        for passage in passages:
            hits = search.find(session, passage.text, mode="vector", limit=1)
            assert list_ids(hits) == [passage.passage_id]

    def test_ignores_vector_length_when_ranking(self, session, add):
        query = get_vector(QUERY)
        add("a", "far and long", vector=tilt(query, 0.9, scale=10))
        add("b", "middle", vector=tilt(query, 0.4))
        add("c", "near and short", vector=tilt(query, 0, scale=0.1))

        assert list_docs(search.find(session, QUERY, mode="vector")) == ["c", "b", "a"]

    def test_uses_only_vectors_of_the_current_model_when_others_are_stored(self, session, con, add):
        query = get_vector(QUERY)
        [far] = add("a", "one", vector=tilt(query, 0.9))
        [near] = add("b", "two", vector=tilt(query, 0.1))
        [stale] = add("c", "three")
        add_vector(con, far.passage_id, query, model="fake/old")
        add_vector(con, near.passage_id, tilt(query, 1), model="fake/old")
        add_vector(con, stale.passage_id, query, model="fake/old")

        hits = search.find(session, QUERY, mode="vector")

        assert list_docs(hits) == ["b", "a"]

    def test_leaves_out_a_zero_vector_when_ranking(self, session, add):
        query = get_vector(QUERY)
        add("a", "chips", vector=[0.0] * len(query))
        add("b", "other", vector=tilt(query, 0.5))

        vector_hits = search.find(session, QUERY, mode="vector")
        hybrid_hits = search.find(session, QUERY, mode="hybrid")

        assert [(hit.passage.doc_id, hit.vector_rank) for hit in vector_hits] == [("b", 1)]
        assert {hit.passage.doc_id: hit.vector_rank for hit in hybrid_hits} == {"a": None, "b": 1}

    @each_vector_mode
    def test_raises_with_both_lengths_when_a_stored_vector_has_another_length(
        self, session, add, mode: Mode
    ):
        add("a", "chips", vector=[0.5] * 13)

        with pytest.raises(ValueError) as caught:
            search.find(session, QUERY, mode=mode)

        for part in (MODEL, "13", str(llm.FAKE_EMBED_DIM)):
            assert part in str(caught.value)

    @each_vector_mode
    def test_sends_the_query_as_it_is_when_embedding(self, session, add, embeds, mode: Mode):
        add("a", "chips", vector=get_vector("chips"))
        embeds.clear()

        search.find(session, "Do Café CHIPS sell?", mode=mode)

        assert embeds == [EmbedCall(MODEL, ["Do Café CHIPS sell?"])]

    @each_vector_mode
    def test_raises_the_embed_error_when_the_model_does_not_answer(
        self, session, add, broken_embed, mode: Mode
    ):
        add("a", "chips", vector=[0.5] * llm.FAKE_EMBED_DIM)

        with pytest.raises(EmbedDown):
            search.find(session, "chips", mode=mode)

        assert list_docs(search.find(session, "chips", mode="text")) == ["a"]

    @pytest.mark.parametrize("stored", ["none", "other-model", "outside-filter"])
    def test_makes_no_embed_call_when_no_passage_in_the_filter_has_a_vector(
        self, session, con, add, embeds, stored: str
    ):
        [first, _] = add("a", "chips tariff", "chips")
        [outside] = add("b", "chips", ticker="OTHER")
        if stored == "other-model":
            add_vector(con, first.passage_id, get_vector(QUERY), model="fake/old")
        if stored == "outside-filter":
            add_vector(con, outside.passage_id, get_vector(QUERY))
        embeds.clear()

        vector_hits = search.find(session, QUERY, ticker="TEST", mode="vector")
        hybrid_hits = search.find(session, QUERY, ticker="TEST", mode="hybrid")

        assert vector_hits == []
        assert list_ids(hybrid_hits) == ["a#00000", "a#00001"]
        assert hybrid_hits == search.find_text(con, QUERY, ticker="TEST")
        assert embeds == []
        assert count_embed_rows(con) == 0


class TestHybrid:
    def test_scores_by_reciprocal_rank_when_lists_differ(self, session, add):
        query = get_vector("chips")
        add("a", "chips chips chips now", vector=tilt(query, 0.9))
        add("b", "chips chips here now", vector=tilt(query, 0.1))
        add("c", "chips are here now")
        add("d", "nothing is here now", vector=tilt(query, 0.5))
        for number in range(4):
            add(f"filler{number}", "nothing to see here")
        ranks = {"a": (1, 3), "b": (2, 1), "c": (3, None), "d": (None, 2)}
        scores = {
            doc_id: sum(1 / (60 + rank) for rank in pair if rank is not None)
            for doc_id, pair in ranks.items()
        }

        hits = search.find(session, "chips")

        assert list_docs(hits) == sorted(scores, key=lambda key: -scores[key])
        assert {h.passage.doc_id: (h.text_rank, h.vector_rank) for h in hits} == ranks
        assert {h.passage.doc_id: h.score for h in hits} == pytest.approx(scores, rel=1e-9)

    def test_fuses_the_full_lists_when_limit_is_small(self, session, add):
        query = get_vector("chips")
        add("a", "chips chips here")
        add("b", "nothing to see", vector=query)
        add("c", "chips are here", vector=tilt(query, 0.5))

        [hit] = search.find(session, "chips", limit=1)

        assert (hit.passage.doc_id, hit.text_rank, hit.vector_rank) == ("c", 2, 2)

    def test_keeps_the_text_rank_when_it_is_far_down_the_list(self, session, add):
        add("a", *["chips chips here"] * 100)
        add("b", "chips are here", vector=get_vector("chips"))
        add("c", *["nothing to see"] * 110)

        [hit] = search.find(session, "chips", limit=1)

        assert (hit.passage.doc_id, hit.text_rank, hit.vector_rank) == ("b", 101, 1)

    @pytest.mark.parametrize(("first_text", "first_vector"), [("a", "b"), ("b", "a")])
    def test_orders_by_passage_id_when_crossed_ranks_give_equal_scores(
        self, session, add, first_text: str, first_vector: str
    ):
        query = get_vector("chips")
        for doc_id in ("b", "a"):
            text = "chips chips here" if doc_id == first_text else "chips are here"
            add(doc_id, text, vector=tilt(query, 0.1 if doc_id == first_vector else 0.6))
        add("filler", "nothing to see", "nothing to do", "nothing to say")

        hits = search.find(session, "chips")

        assert list_docs(hits) == ["a", "b"]
        assert hits[0].score == hits[1].score

    @pytest.mark.parametrize(("in_text", "in_vector"), [("a", "b"), ("b", "a")])
    def test_orders_by_passage_id_when_each_passage_leads_one_list(
        self, session, add, in_text: str, in_vector: str
    ):
        add(in_vector, "nothing to see", vector=get_vector("chips"))
        add(in_text, "chips are here")

        assert list_docs(search.find(session, "chips")) == ["a", "b"]


class TestResult:
    @each_mode
    def test_orders_by_passage_id_when_passages_tie(self, session, add, mode: Mode):
        vector = get_vector("chips")
        for doc_id in ("d", "b", "e", "a", "c"):
            add(doc_id, "chips here", vector=vector)

        hits = search.find(session, "chips", mode=mode, limit=3)

        assert list_docs(hits) == ["a", "b", "c"]
        ranks = [1, 2, 3]
        assert [hit.text_rank for hit in hits] == ([None] * 3 if mode == "vector" else ranks)
        assert [hit.vector_rank for hit in hits] == ([None] * 3 if mode == "text" else ranks)

    @each_mode
    def test_returns_equal_hits_when_called_twice(self, session, add, mode: Mode):
        add("a", *(f"chips number {number % 3}" for number in range(12)))
        search.index(session, "a")

        first = search.find(session, "chips 1", mode=mode)

        assert len(first) == 10
        assert search.find(session, "chips 1", mode=mode) == first

    @each_mode
    @pytest.mark.parametrize(("limit", "count"), [(1, 1), (11, 11), (12, 12), (50, 12)])
    def test_returns_at_most_limit_hits_when_more_match(
        self, session, add, mode: Mode, limit: int, count: int
    ):
        add("a", *["chips"] * 12, vector=get_vector("chips"))

        hits = search.find(session, "chips", mode=mode, limit=limit)

        assert list_ids(hits) == [f"a#{seq:05d}" for seq in range(count)]

    @pytest.mark.parametrize("limit", [0, -1])
    def test_raises_when_limit_is_under_one(self, session, con, add, embeds, limit: int):
        add("a", "chips", vector=get_vector("chips"))
        embeds.clear()

        for mode in MODES:
            with pytest.raises(ValueError, match="limit"):
                search.find(session, "chips", mode=mode, limit=limit)
        with pytest.raises(ValueError, match="limit"):
            search.find_text(con, "chips", limit=limit)

        assert embeds == []

    @each_mode
    def test_returns_nothing_when_store_is_empty(self, session, con, embeds, mode: Mode):
        assert search.find(session, "chips", mode=mode) == []
        assert search.find_text(con, "chips") == []
        assert embeds == []
        assert count_embed_rows(con) == 0

    @each_mode
    @pytest.mark.parametrize("query", ["", "   ", "\t\n"])
    def test_returns_nothing_without_embed_call_when_query_is_blank(
        self, session, con, add, embeds, mode: Mode, query: str
    ):
        add("a", "chips", vector=get_vector("chips"))
        embeds.clear()

        assert search.find(session, query, mode=mode) == []
        assert search.find_text(con, query) == []
        assert embeds == []
        assert count_embed_rows(con) == 0

    @pytest.mark.parametrize("mode", ["text", "vector"])
    def test_scores_by_the_rank_when_one_list_is_used(self, session, add, mode: Mode):
        query = get_vector("chips")
        add("a", "chips are here now", vector=tilt(query, 0.6))
        add("b", "chips chips here now", vector=tilt(query, 0.1))
        add("filler", *["nothing to see"] * 4)

        hits = search.find(session, "chips", mode=mode)

        ranks = [(1, None), (2, None)] if mode == "text" else [(None, 1), (None, 2)]
        assert list_docs(hits) == ["b", "a"]
        assert [(hit.text_rank, hit.vector_rank) for hit in hits] == ranks
        assert [hit.score for hit in hits] == pytest.approx([1 / 61, 1 / 62], rel=1e-9)

    @each_mode
    def test_returns_the_stored_passage_and_url_when_it_matches(
        self, session, con, add, filing: Document, filing_passages: list[Passage], mode: Mode
    ):
        store_document(con, filing, filing_passages)
        vector = get_vector("compute revenue")
        add_vector(con, filing_passages[2].passage_id, vector)
        [upload] = add("upload-0123456789abcdef", "compute", url=None, vector=tilt(vector, 0.5))

        hits = search.find(session, "compute revenue", mode=mode)

        found = {hit.passage.passage_id: hit for hit in hits}
        table = found[filing_passages[2].passage_id]
        assert (table.passage, table.url) == (filing_passages[2], filing.url)
        assert found[upload.passage_id].passage == upload
        assert found[upload.passage_id].url is None


class TestIndex:
    def test_stores_a_vector_per_passage_when_document_is_new(
        self, session, con, add, filing: Document, filing_passages: list[Passage]
    ):
        store_document(con, filing, filing_passages)
        add("other", "Not in this document.")

        count = search.index(session, filing.doc_id)

        vectors = read_vectors(con)
        assert count == 3
        assert sorted(vectors) == [p.passage_id for p in filing_passages]
        for passage in filing_passages:
            assert vectors[passage.passage_id] == pytest.approx(get_vector(passage.text), abs=1e-6)

    def test_embeds_only_the_rest_when_some_passages_have_a_vector(self, session, con, add, embeds):
        [done, *rest] = add("a", "one", "two", "three")
        add_vector(con, done.passage_id, [0.5] * 8)

        count = search.index(session, "a")

        assert count == 2
        assert sorted(text for call in embeds for text in call.texts) == ["three", "two"]
        assert set(read_vectors(con)) == {p.passage_id for p in (done, *rest)}
        assert read_vectors(con)[done.passage_id] == [0.5] * 8

    def test_counts_each_passage_when_two_hold_the_same_text(self, session, con, add):
        passages = add("a", "same", "same", "other")

        assert search.index(session, "a") == 3
        assert set(read_vectors(con)) == {p.passage_id for p in passages}

    def test_returns_zero_without_embed_call_when_document_is_unknown(
        self, session, con, add, embeds
    ):
        add("a", "chips")

        assert search.index(session, "missing") == 0
        assert embeds == []
        assert count_embed_rows(con) == 0
        assert read_vectors(con) == {}

    def test_embeds_nothing_when_called_again(self, session, con, add, embeds):
        add("a", "one", "two")
        assert search.index(session, "a") == 2
        vectors, rows, calls = read_vectors(con), count_embed_rows(con), len(embeds)

        assert search.index(session, "a") == 0

        assert rows > 0
        assert count_embed_rows(con) == rows
        assert len(embeds) == calls
        assert read_vectors(con) == vectors

    def test_embeds_all_passages_again_when_the_model_changes(self, session, con, add, embeds):
        passages = add("a", "one", "two")
        search.index(session, "a")
        old = read_vectors(con)
        embeds.clear()

        count = search.index(set_embed(session, "fake/other"), "a")

        assert count == 2
        assert {call.model for call in embeds} == {"fake/other"}
        assert set(read_vectors(con, "fake/other")) == {p.passage_id for p in passages}
        assert read_vectors(con) == old
        assert set(old) == {p.passage_id for p in passages}

    @pytest.mark.parametrize(("count", "sizes"), [(64, [64]), (65, [64, 1])])
    def test_sends_at_most_64_texts_per_call_when_document_is_long(
        self, session, add, embeds, count: int, sizes: list[int]
    ):
        add("a", *(f"text {number}" for number in range(count)))

        assert search.index(session, "a") == count
        assert [len(call.texts) for call in embeds] == sizes

    def test_keeps_finished_batches_when_a_later_batch_fails(
        self, session, con, add, monkeypatch: pytest.MonkeyPatch
    ):
        passages = add("a", *(f"text {number}" for number in range(150)))
        complete = llm.complete_embedding
        sent: list[list[str]] = []

        def fail_second(
            model: str, texts: list[str], timeout_s: float
        ) -> tuple[list[Vector], llm.Reply]:
            sent.append(list(texts))
            if len(sent) == 2:
                raise EmbedDown(model)
            return complete(model, texts, timeout_s)

        monkeypatch.setattr(llm, "complete_embedding", fail_second)

        with pytest.raises(EmbedDown):
            search.index(session, "a")

        texts = {p.passage_id: p.text for p in passages}
        finished = {texts[passage_id] for passage_id in read_vectors(con)}
        assert finished == set(sent[0])
        assert 0 < len(finished) < 150

        assert search.index(session, "a") == 150 - len(finished)
        resent = [text for batch in sent[2:] for text in batch]
        assert sorted(resent) == sorted(set(texts.values()) - finished)
        assert set(read_vectors(con)) == set(texts)


class TestPrivacy:
    def test_embeds_only_public_text_when_the_model_is_not_local(self, session, con, add, embeds):
        cloud = set_embed(session, CLOUD_MODEL)
        [public] = add("public", "chips for all")
        [private] = add("secret", "chips quokka", private=True)

        counts = [search.index(cloud, doc_id) for doc_id in ("secret", "public")]
        hits = {
            mode: search.find(cloud, "chips", mode=mode, include_private=True) for mode in MODES
        }

        assert counts == [0, 1]
        assert set(read_vectors(con, CLOUD_MODEL)) == {public.passage_id}
        sent = [text for call in embeds for text in call.texts]
        assert public.text in sent
        assert "chips" in sent
        assert not any("quokka" in text for text in sent)
        assert private.passage_id in list_ids(hits["text"])
        assert private.passage_id in list_ids(hits["hybrid"])
        assert list_ids(hits["vector"]) == [public.passage_id]

    def test_embeds_private_text_as_private_when_the_model_is_local(
        self, session, con, add, monkeypatch: pytest.MonkeyPatch
    ):
        flags: dict[str, bool] = {}
        embed = llm.embed
        signature = inspect.signature(embed)

        def record(*args: Any, **kwargs: Any) -> list[Vector]:
            call = signature.bind(*args, **kwargs)
            call.apply_defaults()
            for text in call.arguments["texts"]:
                flags[text] = call.arguments["private"]
            return embed(*args, **kwargs)

        monkeypatch.setattr(llm, "embed", record)
        [private] = add("secret", "chips quokka", private=True)

        assert search.index(session, "secret") == 1

        assert flags == {"chips quokka": True}
        assert set(read_vectors(con)) == {private.passage_id}
        hits = search.find(session, "chips quokka", mode="vector", include_private=True)
        assert list_ids(hits) == [private.passage_id]
        assert search.find(session, "chips quokka", mode="vector") == []

    @each_mode
    def test_keeps_the_query_here_when_mode_is_local_and_the_model_is_not(
        self, session, con, add, embeds, mode: Mode
    ):
        for doc_id, amount in (("a", 0.1), ("b", 0.5)):
            [passage] = add(doc_id, "chips" if doc_id == "b" else "chips and others")
            vector = tilt(get_vector("chips", CLOUD_MODEL), amount)
            add_vector(con, passage.passage_id, vector, model=CLOUD_MODEL)
        add("c", "nothing")
        embeds.clear()

        hits = search.find(set_embed(session, CLOUD_MODEL, "local"), "chips", mode=mode)

        assert list_docs(hits) == ["b", "a"]
        assert hits == search.find_text(con, "chips")
        assert embeds == []
        assert count_embed_rows(con) == 0
        search.find(set_embed(session, CLOUD_MODEL, "cloud"), "chips", mode="vector")
        assert embeds == [EmbedCall(CLOUD_MODEL, ["chips"])]

    @pytest.mark.parametrize("private", [False, True], ids=["public", "private"])
    def test_index_embeds_nothing_when_mode_is_local_and_the_model_is_not(
        self, session, con, add, embeds, private: bool
    ):
        add("a", "chips quokka", private=private)
        add("b", "chips for all")

        count = search.index(set_embed(session, CLOUD_MODEL, "local"), "a")

        assert count == 0
        assert embeds == []
        assert count_embed_rows(con) == 0
        assert read_vectors(con, CLOUD_MODEL) == {}
        assert search.index(set_embed(session, CLOUD_MODEL, "cloud"), "b") == 1
        assert embeds == [EmbedCall(CLOUD_MODEL, ["chips for all"])]

    def test_uses_vectors_when_mode_and_model_are_local(self, session, add, embeds):
        local = set_embed(session, MODEL, "local")
        add("a", "chips")

        assert search.index(local, "a") == 1
        [hit] = search.find(local, "which one")

        assert (hit.text_rank, hit.vector_rank) == (None, 1)
        assert embeds == [EmbedCall(MODEL, ["chips"]), EmbedCall(MODEL, ["which one"])]

    def test_spans_hold_the_document_id_but_no_text_when_exported(
        self, session, add, exporter: InMemorySpanExporter
    ):
        add("doc-1", "chips quokka", "more quokka")

        search.index(session, "doc-1")
        [index_span] = [span for span in exporter.get_finished_spans() if span.name == "embed"]
        for mode in MODES:
            search.find(session, "zebrafish quokka", mode=mode)

        assert json.loads(str((index_span.attributes or {})["metadata"]))["doc_id"] == "doc-1"
        spans = exporter.get_finished_spans()
        assert len([span for span in spans if span.name == "embed"]) == 3
        exported = "".join(span.to_json() for span in spans)
        assert "quokka" not in exported
        assert "zebrafish" not in exported
