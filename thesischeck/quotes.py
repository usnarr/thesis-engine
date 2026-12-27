from collections.abc import Sequence
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

Scale = Literal["one", "thousand", "million", "billion", "trillion"]
Unit = Literal["USD", "USD/shares", "shares", "pct", "bps", "count", "ratio", "none"]
QuoteReason = Literal[
    "quote_too_short",
    "quote_not_found",
    "number_not_in_quote",
    "scale_mismatch",
    "unit_mismatch",
]


class NumberToken(BaseModel):
    text: str
    value: Decimal  # Signed, before the scale.
    decimals: int
    scale: Scale
    currency: bool
    percent: bool
    bps: bool
    start: int  # `start` and `end` are offsets in the normalised text.
    end: int


class NumberClaim(BaseModel):
    value_text: str
    scale: Scale = "one"
    unit: Unit = "none"


class QuoteCheck(BaseModel):
    ok: bool
    reason: QuoteReason | None
    start: int | None  # `start` and `end` are offsets in the source as given, not normalised.
    end: int | None
    numbers: list[NumberToken]  # One matched token per claim, in claim order.


def normalise(text: str) -> str:
    """Unify the Unicode form, quote marks, dashes and whitespace, and drop invisible characters.

    Keep the case.
    """
    raise NotImplementedError


def find_quote(quote: str, source: str) -> tuple[int, int] | None:
    """Return the span of the first match, as offsets in `source` as given.

    The match compares normalised texts and is case-sensitive.
    """
    raise NotImplementedError


def find_numbers(text: str) -> list[NumberToken]:
    """Read the numbers of `normalise(text)`, not of `text` as given."""
    raise NotImplementedError


def match_number(claim: NumberClaim, tokens: Sequence[NumberToken]) -> NumberToken | QuoteReason:
    """Return the first token that equals the claim in value, scale and unit.

    Without such a token, return the reason of the first rule that fails.
    The value ignores the sign and has no tolerance.
    """
    raise NotImplementedError


def check_quote(
    quote: str,
    source: str,
    numbers: Sequence[NumberClaim] = (),
    stated: Sequence[str] = (),
    min_chars: int = 20,
) -> QuoteCheck:
    """Check the quote against `source`, then the numbers against the quote.

    Each claim in `numbers` and each number in a `stated` text must match a number of the quote.
    `min_chars` applies to the normalised quote. The result holds the first failure.
    """
    raise NotImplementedError


def contains_term(term: str, text: str) -> bool:
    """Match whole words after `normalise`, in any case."""
    raise NotImplementedError
