import datetime as dt
from collections.abc import Sequence
from typing import Literal

import duckdb
from pydantic import BaseModel

from thesischeck import llm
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


class SearchHit(BaseModel):
    passage: Passage
    score: float
    text_rank: int | None
    vector_rank: int | None
    url: str | None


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
    raise NotImplementedError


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
    raise NotImplementedError


def index(session: llm.Session, doc_id: str) -> int:
    """Embed the passages without a vector of the current embed model. Return their count.

    Refresh the full-text index. A private passage gets no vector if the embed model is not local.
    """
    raise NotImplementedError
