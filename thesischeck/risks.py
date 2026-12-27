import datetime as dt
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from thesischeck.passages import Passage

LABELS: tuple[str, ...] = (
    "demand",
    "supply",
    "competition",
    "regulatory",
    "legal",
    "financial",
    "technology",
    "macro",
    "people",
    "other",
)


class RiskChange(BaseModel):
    change: Literal["added", "removed"]
    passage: Passage  # From the current filing if added, from the prior filing if removed.
    known_at: dt.date  # Of the current filing, also for a removed passage.


def diff(
    current: Sequence[Passage], prior: Sequence[Passage], threshold: float = 0.8
) -> list[RiskChange]:
    """Return each paragraph of either filing that has no similar paragraph in the other.

    Two paragraphs are similar at a ratio of `threshold` or more. An empty `prior` gives no change.
    """
    raise NotImplementedError
