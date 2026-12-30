import datetime as dt
from collections.abc import Sequence
from itertools import batched
from typing import Any, Literal

import duckdb
from pydantic import BaseModel

from thesischeck import llm, store
from thesischeck.companies import clean_ticker
from thesischeck.config import Config
from thesischeck.passages import Passage

DDL = """
CREATE TABLE IF NOT EXISTS passage_vectors (
    passage_id VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    vector FLOAT[] NOT NULL,
    created_at TIMESTAMP NOT NULL,
    PRIMARY KEY (passage_id, model)
);
"""

BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60
EMBED_BATCH = 64

# Both rankings read passages only through `scope`. A word count over the whole table would let a
# later or a private passage change the order of a search that must not see it.
# The date and the private flag of the document count too. A passage row that disagrees with its
# document must not show text that the document hides.
SCOPE_SQL = """
WITH scope AS (
    SELECT p.passage_id, p.text FROM passages p JOIN documents d USING (doc_id)
    WHERE ($ticker::VARCHAR IS NULL OR p.ticker = $ticker)
      AND ($doc_types::VARCHAR[] IS NULL OR list_contains($doc_types::VARCHAR[], p.doc_type))
      AND ($sections::VARCHAR[] IS NULL OR list_contains($sections::VARCHAR[], p.section))
      AND ($as_of::DATE IS NULL OR greatest(p.known_at, d.known_at) <= $as_of::DATE)
      AND ($include_private OR NOT (p.private OR d.private))
)
"""


def build_words_sql(value: str) -> str:
    """Return the SQL that splits the SQL expression `value` into its words."""
    return rf"regexp_extract_all(strip_accents(lower({value})), '[\p{{L}}\p{{Nd}}]+')"


QUERY_SIZE_SQL = f"SELECT len({build_words_sql('$query')})"

# The sum has an order because a float sum depends on the order of its terms. Without it, equal
# passages can get scores that differ in the last bit, and the tie does not break by id.
TEXT_SQL = f"""
{SCOPE_SQL},
split AS MATERIALIZED (SELECT passage_id, {build_words_sql("text")} AS words FROM scope),
query AS (SELECT DISTINCT unnest({build_words_sql("$query")}) AS word),
totals AS (SELECT count(*) AS passages, avg(len(words)) AS mean_size FROM split),
matches AS (
    SELECT passage_id, word, count(*) AS uses
    FROM (SELECT passage_id, unnest(words) AS word FROM split) SEMI JOIN query USING (word)
    GROUP BY passage_id, word
),
weights AS (
    SELECT word, ln(1 + (any_value(passages) - count(*) + 0.5) / (count(*) + 0.5)) AS weight
    FROM matches CROSS JOIN totals
    GROUP BY word
),
parts AS (
    SELECT passage_id,
           weight * uses * ({BM25_K1} + 1)
           / (uses + {BM25_K1} * (1 - {BM25_B} + {BM25_B} * len(words) / mean_size)) AS part
    FROM matches JOIN weights USING (word) JOIN split USING (passage_id) CROSS JOIN totals
)
SELECT passage_id FROM parts
GROUP BY passage_id
ORDER BY sum(part ORDER BY part) DESC, passage_id
"""

VECTOR_SIZES_SQL = f"""
{SCOPE_SQL}
SELECT DISTINCT len(vector) FROM scope JOIN passage_vectors USING (passage_id)
WHERE model = $model
"""

# DuckDB can compute the cosine below the join, so on vectors outside `scope`. It raises on another
# length, and the CASE keeps such a hidden vector from failing the search.
# The cosine of a zero vector is NaN, and DuckDB sorts NaN above every number.
VECTOR_SQL = f"""
{SCOPE_SQL},
cosines AS (
    SELECT passage_id,
           CASE WHEN len(vector) = len($vector::FLOAT[])
                THEN list_cosine_similarity(vector, $vector::FLOAT[]) END AS cosine
    FROM scope JOIN passage_vectors USING (passage_id)
    WHERE model = $model
)
SELECT passage_id FROM cosines
WHERE NOT isnan(cosine)
ORDER BY cosine DESC, passage_id
"""


class SearchHit(BaseModel):
    passage: Passage
    score: float
    text_rank: int | None
    vector_rank: int | None
    url: str | None


def check_limit(limit: int) -> None:
    if limit < 1:
        raise ValueError(f"limit is {limit}. Use a limit of 1 or more.")


def can_embed(config: Config) -> bool:
    """Return False when the privacy mode keeps all text away from the embed model."""
    return config.privacy_mode != "local" or llm.is_local(config, "embed")


def list_values(name: str, values: Sequence[str] | None) -> list[str] | None:
    # A string is a sequence of its characters, so it would pass as a filter that matches nothing.
    if isinstance(values, str):
        raise TypeError(f'{name} is the string "{values}". Pass a list of strings.')
    return None if values is None else list(values)


def build_filters(
    ticker: str | None,
    doc_types: Sequence[str] | None,
    sections: Sequence[str] | None,
    as_of: dt.date | None,
    include_private: bool,
) -> dict[str, Any]:
    """Return the parameters of `SCOPE_SQL`."""
    return {
        "ticker": None if ticker is None else clean_ticker(ticker),
        "doc_types": list_values("doc_types", doc_types),
        "sections": list_values("sections", sections),
        "as_of": as_of,
        "include_private": include_private,
    }


def rank_text(con: duckdb.DuckDBPyConnection, query: str, filters: dict[str, Any]) -> list[str]:
    """Return the ids of the passages with a query word, best BM25 score first."""
    [(size,)] = con.execute(QUERY_SIZE_SQL, {"query": query}).fetchall()
    if size == 0:
        return []
    return [row[0] for row in con.execute(TEXT_SQL, {**filters, "query": query}).fetchall()]


def rank_vectors(session: llm.Session, query: str, filters: dict[str, Any]) -> list[str]:
    """Return the ids of the passages with a vector of the current model, best cosine first.

    Embed the query only when there is such a passage. Raise `ValueError` when a stored vector and
    the query vector differ in length.
    """
    model = session.config.models.embed
    params = {**filters, "model": model}
    sizes = {row[0] for row in session.con.execute(VECTOR_SIZES_SQL, params).fetchall()}
    if not sizes:
        return []
    [vector] = llm.embed(session, [query])
    wrong = sorted(sizes - {len(vector)})
    if wrong:
        raise ValueError(
            f"Stored vectors of {model} have length {', '.join(map(str, wrong))}, but the query "
            f"vector has length {len(vector)}. Delete the rows of this model from passage_vectors "
            f'and the "{llm.CACHE_FOLDER}" folder under cache_path, which also holds the cached '
            "model replies. Then index each document again."
        )
    rows = session.con.execute(VECTOR_SQL, {**params, "vector": vector}).fetchall()
    return [row[0] for row in rows]


def fuse(
    con: duckdb.DuckDBPyConnection, text_ids: list[str], vector_ids: list[str], limit: int
) -> list[SearchHit]:
    """Return the best `limit` hits by reciprocal rank fusion of the two ranked lists.

    The passage of a hit is private if its document is, and has the later `known_at` of the two.
    """
    text_ranks = {passage_id: rank for rank, passage_id in enumerate(text_ids, start=1)}
    vector_ranks = {passage_id: rank for rank, passage_id in enumerate(vector_ids, start=1)}
    scores = {
        passage_id: sum(
            1 / (RRF_K + ranks[passage_id])
            for ranks in (text_ranks, vector_ranks)
            if passage_id in ranks
        )
        for passage_id in text_ranks | vector_ranks
    }
    best = sorted(scores, key=lambda passage_id: (-scores[passage_id], passage_id))[:limit]
    rows = store.fetch_dicts(
        con,
        "SELECT p.* REPLACE (p.private OR d.private AS private, "
        "greatest(p.known_at, d.known_at) AS known_at), d.url "
        "FROM passages p JOIN documents d USING (doc_id) "
        "WHERE p.passage_id IN (SELECT unnest(?::VARCHAR[]))",
        [best],
    )
    hits = [
        SearchHit(
            passage=Passage.model_validate(row),
            score=scores[row["passage_id"]],
            text_rank=text_ranks.get(row["passage_id"]),
            vector_rank=vector_ranks.get(row["passage_id"]),
            url=row["url"],
        )
        for row in rows
    ]
    return sorted(hits, key=lambda hit: (-hit.score, hit.passage.passage_id))


def find(
    session: llm.Session,
    query: str,
    ticker: str | None = None,
    doc_types: Sequence[str] | None = None,
    sections: Sequence[str] | None = None,
    as_of: dt.date | None = None,
    limit: int = 10,
    mode: Literal["hybrid", "text", "vector"] = "hybrid",
    include_private: bool = False,
) -> list[SearchHit]:
    """Return the best passages with `known_at <= as_of`, best first.

    The filters apply before the ranking. In `local` privacy mode with an embed model that is not
    local, every mode falls back to `text`, so the query stays on the machine.
    """
    check_limit(limit)
    filters = build_filters(ticker, doc_types, sections, as_of, include_private)
    if not query.strip():
        return []
    if not can_embed(session.config):
        mode = "text"
    text_ids = [] if mode == "vector" else rank_text(session.con, query, filters)
    vector_ids = [] if mode == "text" else rank_vectors(session, query, filters)
    return fuse(session.con, text_ids, vector_ids, limit)


def find_text(
    con: duckdb.DuckDBPyConnection,
    query: str,
    ticker: str | None = None,
    doc_types: Sequence[str] | None = None,
    sections: Sequence[str] | None = None,
    as_of: dt.date | None = None,
    limit: int = 10,
    include_private: bool = False,
) -> list[SearchHit]:
    """Search as `find` does in `text` mode, for a caller without a session. Call no model."""
    check_limit(limit)
    filters = build_filters(ticker, doc_types, sections, as_of, include_private)
    return fuse(con, rank_text(con, query, filters), [], limit)


def index(session: llm.Session, doc_id: str) -> int:
    """Embed the passages without a vector of the current embed model. Return their count.

    A private passage gets no vector if the embed model is not local. In `local` privacy mode with
    such a model, no passage gets one. If a batch fails, the vectors of the earlier batches stay.
    """
    if not can_embed(session.config):
        return 0
    model = session.config.models.embed
    rows = store.fetch_dicts(
        session.con,
        "SELECT p.passage_id, p.text, p.private OR d.private AS private "
        "FROM passages p JOIN documents d USING (doc_id) "
        "WHERE p.doc_id = ? AND (? OR NOT (p.private OR d.private)) AND p.passage_id NOT IN "
        "(SELECT passage_id FROM passage_vectors WHERE model = ?) ORDER BY p.seq",
        [doc_id, llm.is_local(session.config, "embed"), model],
    )
    for batch in batched(rows, EMBED_BATCH):
        vectors = llm.embed(
            session,
            [row["text"] for row in batch],
            {"doc_id": doc_id},
            private=any(row["private"] for row in batch),
        )
        session.con.execute(
            "INSERT INTO passage_vectors (passage_id, model, vector, created_at) "
            "SELECT unnest(?::VARCHAR[]), ?, unnest(?::FLOAT[][]), ?",
            [[row["passage_id"] for row in batch], model, vectors, store.naive_utc(llm.now())],
        )
    return len(rows)
