import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from decimal import Decimal
from functools import cache
from itertools import accumulate, pairwise
from typing import Literal, NamedTuple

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

# Unicode category Cf. A scan of all code points would add 0.2 s to each import.
FORMAT_CHARS = (
    *((0x00AD, 0x00AD), (0x0600, 0x0605), (0x061C, 0x061C), (0x06DD, 0x06DD), (0x070F, 0x070F)),
    *((0x0890, 0x0891), (0x08E2, 0x08E2), (0x180E, 0x180E), (0x200B, 0x200F), (0x202A, 0x202E)),
    *((0x2060, 0x2064), (0x2066, 0x206F), (0xFEFF, 0xFEFF), (0xFFF9, 0xFFFB), (0x110BD, 0x110BD)),
    *((0x110CD, 0x110CD), (0x13430, 0x1343F), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A)),
    *((0xE0001, 0xE0001), (0xE0020, 0xE007F)),
)
# Digits that are not decimal digits but become digits in NFKC. Vulgar fractions are not here.
FOOTNOTE_DIGITS = (
    *((0x00B2, 0x00B3), (0x00B9, 0x00B9), (0x2070, 0x2070), (0x2074, 0x2079), (0x2080, 0x2089)),
    *((0x2460, 0x249B), (0x24EA, 0x24EA), (0x3251, 0x325F), (0x32B1, 0x32BF), (0x1F100, 0x1F10A)),
)
CLEAN = str.maketrans(
    dict.fromkeys("\u2018\u2019\u201a\u2032", "'")
    | dict.fromkeys("\u201c\u201d\u201e\u2033", '"')
    | dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-")
    | {
        chr(code): ""
        for first, last in FORMAT_CHARS + FOOTNOTE_DIGITS
        for code in range(first, last + 1)
    }
)
MIXED_FRACTION = re.compile(r"(?<=\d)(?=[\u00bc-\u00be\u2150-\u215f\u2189])")

# No letter, digit or fraction slash on this side.
OPEN = r"(?<![^\W_])(?<!\u2044)"
CLOSED = r"(?![^\W_]|\u2044)"
SIGN = r"(?<![^ ($])-"
# A group that is not three digits long is a separate number: `1,23` is 1 and 23.
INTEGER = r"(?>\d{1,3}(?:,\d{3})+(?!\d)|\d+)"
# A point after a letter, a digit or a point is punctuation, so `...5` is 5 and not 0.5.
PLAIN = rf"(?:{INTEGER}(?:\.\d+)?|(?<![^\W_])(?<!\.)\.\d+)"
FRACTION = r"\d+\u2044[1-9]\d*"
# Only common denominators, so that the date `5 12/27/2026` and the ratio `24 7/365` stay apart.
ASCII_FRACTION = r"\d+/(?:[2-689]|1[026]|32|64|100)(?![\d/])"
DIGITS = rf"(?>{INTEGER}(?:\ {FRACTION}|[ -]{ASCII_FRACTION})|{PLAIN})"
# The last branch takes the digits that the first one rejects. Without it the search would go on
# inside them and read `04` in `Q43.04`.
NUMBER = re.compile(
    rf"""
    (?:(?P<outer_dollar>\$)?(?P<parenthesis>\())?
    (?P<minus>{SIGN})?(?P<dollar>\$)?(?P<inner_minus>{SIGN})?
    {OPEN}(?P<digits>{DIGITS})
    (?P<closed>(?(parenthesis)\)|(?!)))?
    (?P<suffix>
        (?P<percent>%|(?:[ -]percent|\ percentage\ points?){CLOSED})
        | (?P<bps>(?:\ basis\ points?|\ ?bps){CLOSED})
        | (?P<scale>
            (?:[ -]?(?i:thousand|million|billion|trillion)|\ ?(?:mm|mn|bn|tn)){CLOSED}
            | [KMB]{CLOSED}
            | (?(outer_dollar)[km]|(?(dollar)[km]|(?!))){CLOSED}
        )
        (?P<scaled_dollars>\ (?:dollars|USD){CLOSED})?
        | (?P<dollars>\ (?:dollars|USD){CLOSED})
    )?
    (?(suffix)|(?(closed)|(?=[xm]?{CLOSED})))
    (?(parenthesis)(?(closed)|\)))
    | {DIGITS}
    """,
    re.VERBOSE,
)
SCALE_OR_PERCENT = rf"""
    (?:
        %
        | (?:
            (?:hundred|thousand|million|billion|trillion|quadrillion|lakh|crore|dozen)s?
            | thou|mill?|mio|mln|mm|mn|bil|bln|bn|trn?|tn
            | per[ -]?cent|percentage|pct|ppt?s?|bps?|basis[ -]points?
        ){CLOSED}
        | [kmbt](?![\w&])
    )
"""
UNREAD = re.compile(SCALE_OR_PERCENT, re.VERBOSE | re.IGNORECASE)
# What can stand between a number and its scale word: spaces, marks, and notes such as `(1)`.
GAP = re.compile(
    rf"""
    (?:
        [(\[](?!{SCALE_OR_PERCENT})[^\W_]{{1,3}}(?:(?:,\ ?|\ )[^\W_]{{1,3}})*[)\]]
        | [^\w%.,;:!?]
        | _
    )*+
    """,
    re.VERBOSE | re.IGNORECASE,
)
# `1 234` can be one number or two.
SPACED = re.compile(rf"{OPEN}(?<!\d[.,])\d{{1,3}}(?:\ \d{{3}})+(?!\d)(?:[.,]\d+)*")
US_DOLLAR = re.compile(r"(?:(?<![^\W\d_])|(?<=(?<![^\W\d_])US))\$")
CLAIM_VALUE = re.compile(rf"[+-]?(?P<bare>{PLAIN})|\([+-]?(?P<enclosed>{PLAIN})\)")
SCALES: dict[str, Scale] = {
    "k": "thousand",
    "thousand": "thousand",
    "m": "million",
    "mm": "million",
    "mn": "million",
    "million": "million",
    "b": "billion",
    "bn": "billion",
    "billion": "billion",
    "tn": "trillion",
    "trillion": "trillion",
}
# The longest first half of a range, `between $2 1/2 percentage points and`, has six words.
CONTEXT_WORDS = 8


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


class Match(NamedTuple):
    before: str  # The normalised source on each side of the quote.
    after: str
    start: int
    end: int


def normalise(text: str) -> str:
    """Unify the Unicode form, quote marks, dashes and whitespace, and drop format characters.

    Superscript, subscript, circled, parenthesised and full-stop digits are dropped too, because
    they are footnote marks. Keep the case.
    """
    # NFKC splits U+2033, turns a footnote mark into a digit and joins `2` to a vulgar fraction.
    text = MIXED_FRACTION.sub(" ", text.translate(CLEAN))
    # NFKC gives a mapped dash for some compatibility forms.
    text = unicodedata.normalize("NFKC", text).translate(CLEAN)
    return " ".join(text.split())


def get_gap(held: str, char: str) -> str | None:
    """Return what `normalise` leaves between the two, or None if it joins them."""
    if unicodedata.combining(unicodedata.normalize("NFKD", char)[0]):
        return None
    if char.isascii():
        return ""
    joined = normalise(held + char)
    for gap in ("", " "):
        if joined == f"{normalise(held)}{gap}{normalise(char)}":
            return gap
    return None


def find_cuts(word: str) -> tuple[dict[int, int], dict[int, int]]:
    """Map the offsets of the normalised word where a match may start, and may end, to `word`.

    An offset inside one source character has no entry.
    """
    starts: dict[int, int] = {}
    ends: dict[int, int] = {}
    held, size, stop = "", 0, 0
    for at, char in enumerate(word):
        if not normalise(char):
            continue
        gap = get_gap(held, char) if held else ""
        if gap is None:
            held += char
        else:
            size += len(normalise(held))
            ends[size] = stop
            size += len(gap)
            starts[size] = at
            held = char
        stop = at + 1
    ends[size + len(normalise(held))] = stop
    return starts, ends


def locate(wanted: str, source: str) -> Match | None:
    """Find a normalised quote in `source` as given."""
    if not wanted:
        return None
    words: list[re.Match[str]] = []
    texts: list[str] = []
    for word in re.finditer(r"\S+", source):
        text = word[0] if word[0].isascii() else normalise(word[0])
        if text:
            words.append(word)
            texts.append(text)
    normal = " ".join(texts)
    offsets = list(accumulate((len(text) + 1 for text in texts), initial=0))
    # Many rejected matches can lie in one long word.
    get_cuts = cache(find_cuts)
    at = normal.find(wanted)
    while at >= 0:
        stop = at + len(wanted)
        first, last = bisect_right(offsets, at) - 1, bisect_left(offsets, stop) - 1
        start = get_cuts(words[first][0])[0].get(at - offsets[first])
        end = get_cuts(words[last][0])[1].get(stop - offsets[last])
        if start is not None and end is not None:
            start, end = words[first].start() + start, words[last].start() + end
            return Match(normal[:at], normal[stop:], start, end)
        at = normal.find(wanted, at + 1)
    return None


def find_quote(quote: str, source: str) -> tuple[int, int] | None:
    """Return the span of the first match, as offsets in `source` as given.

    The match compares normalised texts and is case-sensitive.
    """
    match = locate(normalise(quote), source)
    return (match.start, match.end) if match else None


def read_value(digits: str) -> Decimal:
    whole, *fraction = re.split(r"[ \u2044/-]", digits.replace(",", ""))
    if not fraction:
        return Decimal(whole)
    top, bottom = fraction
    return Decimal(whole) + Decimal(top) / Decimal(bottom)


def read_token(match: re.Match[str]) -> NumberToken:
    value = read_value(match["digits"])
    dollar = match.start("outer_dollar" if match["outer_dollar"] else "dollar")
    return NumberToken(
        text=match["digits"],
        # `-value` would round to the 28 digits of the decimal context.
        value=value.copy_negate()
        if match["parenthesis"] or match["minus"] or match["inner_minus"]
        else value,
        decimals=len(f"{value:f}".partition(".")[2]),
        scale=SCALES[match["scale"].lstrip(" -").lower()] if match["scale"] else "one",
        currency=bool(
            match["dollars"]
            or match["scaled_dollars"]
            or (dollar >= 0 and US_DOLLAR.match(match.string, dollar))
        ),
        percent=match["percent"] is not None,
        bps=match["bps"] is not None,
        start=match.start(),
        end=match.end(),
    )


def is_range(text: str, first: NumberToken, second: NumberToken) -> bool:
    joint = text[first.end : second.start]
    if joint == " and ":
        return text[max(first.start - len("between "), 0) : first.start].lower() == "between "
    return joint in (" to ", "-", " - ")


def is_year(token: NumberToken) -> bool:
    has_unit = token.scale != "one" or token.currency or token.percent or token.bps
    return len(token.text) == 4 and 1900 <= token.value <= 2100 and not has_unit


def share_units(text: str, first: NumberToken, second: NumberToken) -> None:
    """Give each number of the range `first` to `second` the unit that only the other one shows."""
    first_dollar = "$" in text[first.start : first.end]
    second_dollar = "$" in text[second.start : second.end]
    second_rate = second.percent or second.bps
    trailing_unit = first.percent or first.bps or (first.currency and not first_dollar)
    if first.scale == "one" and not trailing_unit and not is_year(first):
        if first_dollar:
            first.scale = second.scale
        elif not second_dollar:
            first.scale, first.currency = second.scale, second.currency
            first.percent, first.bps = second.percent, second.bps
    if first_dollar and not second_dollar and not second_rate and not is_year(second):
        second.currency = second.currency or first.currency


def find_numbers(text: str) -> list[NumberToken]:
    """Read the numbers of `normalise(text)`, not of `text` as given."""
    text = normalise(text)
    tokens = [read_token(match) for match in NUMBER.finditer(text) if match["digits"]]
    for first, second in pairwise(tokens):
        if is_range(text, first, second):
            share_units(text, first, second)
    return tokens


def fits_unit(token: NumberToken, unit: Unit) -> bool:
    match unit:
        case "USD" | "USD/shares":
            return token.currency
        case "pct":
            return token.percent
        case "bps":
            return token.bps
        case "shares" | "count" | "ratio" | "none":
            return not (token.currency or token.percent or token.bps)


def match_number(claim: NumberClaim, tokens: Sequence[NumberToken]) -> NumberToken | QuoteReason:
    """Return the first token that equals the claim in value, scale and unit.

    Without such a token, return the reason of the first rule that no token passes.
    The value ignores the sign and has no tolerance.
    """
    number = CLAIM_VALUE.fullmatch(normalise(claim.value_text))
    if number is None:
        return "number_not_in_quote"
    value = read_value(number["bare"] or number["enclosed"])
    same_value = [token for token in tokens if token.value.copy_abs() == value]
    if not same_value:
        return "number_not_in_quote"
    same_scale = [token for token in same_value if token.scale == claim.scale]
    if not same_scale:
        return "scale_mismatch"
    for token in same_scale:
        if fits_unit(token, claim.unit):
            return token
    return "unit_mismatch"


def drop_unread(text: str, tokens: Sequence[NumberToken]) -> list[NumberToken]:
    """Leave out each number that `text` can mean in another way than `find_numbers` reads it.

    That is a number with an unread scale or percent word after it, also when the number has its own
    unit: `$5 million (B)`. Only spaces, marks and short notes such as `(1)` may stand between them,
    and a number in such a note goes too. A word inside a note, as in `5 (in bn)`, does not count.
    That is also each part of a number with spaces, such as `1 234`. The first number of a range
    goes with the second.
    """
    spaced = {at for match in SPACED.finditer(text) for at in range(*match.span())}
    kept: list[NumberToken] = []
    unread: re.Match[str] | None = None
    stop = 0
    for token in tokens:
        # A number inside the last gap has the same word after it. A second scan would be quadratic.
        if token.start >= stop or (unread is None and token.end > stop):
            gap = GAP.match(text, token.end)
            stop = gap.end() if gap else token.end
            unread = UNREAD.match(text, stop)
            stop = unread.end() if unread else stop
        if unread is None and spaced.isdisjoint(range(token.start, token.end)):
            kept.append(token)
            continue
        while kept and is_range(text, kept[-1], token):
            token = kept.pop()
    return kept


def find_whole_numbers(wanted: str, match: Match) -> list[NumberToken]:
    """Return the numbers of the quote that the source reads in full, and the same way, there."""
    before = " ".join(match.before.rsplit(" ", CONTEXT_WORDS)[-CONTEXT_WORDS:])
    after = " ".join(match.after.split(" ", CONTEXT_WORDS)[:CONTEXT_WORDS])
    around = f"{before}{wanted}{after}"
    in_source = {
        token.start - len(before): token for token in drop_unread(around, find_numbers(around))
    }
    return [
        token
        for token in find_numbers(wanted)
        if (whole := in_source.get(token.start))
        and whole.model_copy(update={"start": token.start, "end": whole.end - len(before)}) == token
    ]


def check_quote(
    quote: str,
    source: str,
    numbers: Sequence[NumberClaim] = (),
    min_chars: int = 20,
) -> QuoteCheck:
    """Check the quote against `source`, then the numbers against the quote.

    Each claim in `numbers` must match a number of the quote that the quote does not cut.
    A number that `drop_unread` leaves out matches no claim, also when it has its own unit.
    `min_chars` applies to the normalised quote. The result holds the first failure.
    """
    wanted = normalise(quote)
    if len(wanted) < min_chars:
        return QuoteCheck(ok=False, reason="quote_too_short", start=None, end=None, numbers=[])
    match = locate(wanted, source)
    if match is None:
        return QuoteCheck(ok=False, reason="quote_not_found", start=None, end=None, numbers=[])
    tokens = find_whole_numbers(wanted, match)
    matched: list[NumberToken] = []
    for claim in numbers:
        found = match_number(claim, tokens)
        if not isinstance(found, NumberToken):
            return QuoteCheck(ok=False, reason=found, start=match.start, end=match.end, numbers=[])
        matched.append(found)
    return QuoteCheck(ok=True, reason=None, start=match.start, end=match.end, numbers=matched)


def contains_term(term: str, text: str) -> bool:
    """Match whole words after `normalise`, in any case."""
    wanted = re.escape(normalise(term))
    if not wanted:
        return False
    return bool(re.search(rf"(?<!\w){wanted}(?!\w)", normalise(text), re.IGNORECASE))
