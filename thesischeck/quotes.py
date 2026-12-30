import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Collection, Iterable, Sequence
from decimal import Decimal
from functools import cache
from itertools import groupby, pairwise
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

ReadRule = Literal["any_case", "as_written", "with_dollar", "joined_with_dollar", "never"]


class ScaleWord(NamedTuple):
    text: str
    scale: Scale | None  # None if the word is known but its number is refused.
    read: ReadRule


SCALE_WORDS = (
    ScaleWord("thousand", "thousand", "any_case"),
    ScaleWord("million", "million", "any_case"),
    ScaleWord("billion", "billion", "any_case"),
    ScaleWord("trillion", "trillion", "any_case"),
    ScaleWord("mn", "million", "as_written"),
    ScaleWord("bn", "billion", "as_written"),
    # Without a dollar these are millimetres, tonnes and names such as `3M` and `401K`.
    ScaleWord("mm", "million", "with_dollar"),
    ScaleWord("tn", "trillion", "with_dollar"),
    ScaleWord("K", "thousand", "joined_with_dollar"),
    ScaleWord("k", "thousand", "joined_with_dollar"),
    ScaleWord("M", "million", "joined_with_dollar"),
    ScaleWord("m", "million", "joined_with_dollar"),
    ScaleWord("B", "billion", "joined_with_dollar"),
    *(
        ScaleWord(text, None, "never")
        for text in (
            *("hundred", "hundreds", "thousands", "millions", "billions", "trillions"),
            *("quadrillion", "quadrillions", "lakh", "lakhs", "lac", "lacs", "crore", "crores"),
            *("cr", "dozen", "dozens", "milliard", "milliards", "billiard", "billiards", "thou"),
            *("mill", "mil", "mio", "mln", "mmm", "bil", "bln", "tril", "trn", "b", "t"),
        )
    ),
)
SCALES: dict[str, Scale] = {word.text.lower(): word.scale for word in SCALE_WORDS if word.scale}


def join_words(words: Iterable[str]) -> str:
    """Return the words as one regex alternation, the longest first."""
    return "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))


def join_scales(rule: ReadRule) -> str:
    return join_words(word.text for word in SCALE_WORDS if word.read == rule)


FULL_SCALE = join_scales("any_case")
DOLLAR_SCALE = join_scales("with_dollar")
JOINED_SCALE = join_scales("joined_with_dollar")

# No letter, digit, fraction slash or signed exponent on this side.
OPEN = r"(?<![^\W_])(?<!\u2044)(?<!\d[eE][-+])"
CLOSED = r"(?![^\W_]|\u2044)"

CODE_WORDS = (
    r"AED|AFN|ALL|AMD|ANG|AOA|ARS|AUD|AWG|AZN|BAM|BBD|BDT|BGN|BHD|BIF|BMD|BND|BOB|BRL|BSD|BTN|BWP|"
    r"BYN|BZD|CAD|CDF|CHF|CLP|CNH|CNY|COP|CRC|CUP|CVE|CZK|DJF|DKK|DOP|DZD|EGP|ERN|ETB|EUR|FJD|FKP|"
    r"GBP|GEL|GHS|GIP|GMD|GNF|GTQ|GYD|HKD|HNL|HTG|HUF|IDR|ILS|INR|IQD|IRR|ISK|JMD|JOD|JPY|KES|KGS|"
    r"KHR|KMF|KPW|KRW|KWD|KYD|KZT|LAK|LBP|LKR|LRD|LSL|LYD|MAD|MDL|MGA|MKD|MMK|MNT|MOP|MRU|MUR|MVR|"
    r"MWK|MXN|MYR|MZN|NAD|NGN|NIO|NOK|NPR|NZD|OMR|PAB|PEN|PGK|PHP|PKR|PLN|PYG|QAR|RMB|RON|RSD|RUB|"
    r"RWF|SAR|SBD|SCR|SDG|SEK|SGD|SHP|SLE|SOS|SRD|SSP|STN|SVC|SYP|SZL|THB|TJS|TMT|TND|TOP|TRY|TTD|"
    r"TWD|TZS|UAH|UGX|UYU|UZS|VED|VES|VND|VUV|WST|XAF|XCD|XCG|XOF|XPF|YER|ZAR|ZMW|ZWG"
)
# Upper case only, because `all` and `try` are words. The look ahead only saves time.
CURRENCY_CODES = rf"(?-i:(?=[A-Z]{{3}})(?:{CODE_WORDS}))"
CURRENCY_NOUNS = (
    r"euros?|yen|yuan|renminbi|pounds?|sterling|won|rupees?|francs?|pesos?|reais|krona|kronor|"
    r"kroner?|rand|rou?bles?|zloty|lira|shekels?|baht|ringgit|rupiah|dong|riyals?|dirhams?|forint|"
    r"koruna|cents?|rs"
)
DOLLAR_PLACES = join_words(
    ("Canadian", "Australian", "Hong Kong", "New Zealand", "New Taiwan", "Taiwan", "Singapore")
)
# The currency symbols of Unicode, category Sc, that `normalise` leaves in a text.
CURRENCY_MARKS = (
    r"$\u00a2-\u00a5\u058f\u060b\u07fe\u07ff\u09f2\u09f3\u09fb\u0af1\u0bf9\u0e3f\u17db"
    r"\u20a0-\u20c0\ua838\U00011fdd-\U00011fe0\U0001e2ff\U0001ecb0"
)
DOLLARS = rf"\ (?:dollars|USD){CLOSED}"
# A noun before a `$` is a word of the sentence: `won $6 million`.
FOREIGN_BEFORE = re.compile(rf"{OPEN}(?:{CURRENCY_CODES}|(?i:{DOLLAR_PLACES}))[ (\[-]*\Z")
FOREIGN = rf"(?:{CURRENCY_CODES}|(?i:{CURRENCY_NOUNS}|{DOLLAR_PLACES})){CLOSED}"
FOREIGN_AFTER = re.compile(rf"[ (\[-]*{FOREIGN}")
# The text before a number that a pattern reads: enough for `[three-quarters of a `.
LOOK_BACK = 24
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
            (?:[ -]?(?i:{FULL_SCALE})|\ ?(?:{join_scales("as_written")})){CLOSED}
            | (?:\ ?(?:{DOLLAR_SCALE})|(?:{JOINED_SCALE})){CLOSED}
            (?:(?={DOLLARS})|(?(dollar)|(?(outer_dollar)|(?!))))
        )
        (?P<scaled_dollars>{DOLLARS})?
        | (?P<dollars>{DOLLARS})
    )?
    (?(suffix)|(?(closed)|(?=(?:x|{DOLLAR_SCALE}|{JOINED_SCALE})?{CLOSED})))
    (?(parenthesis)(?(closed)|\)))
    | {DIGITS}
    """,
    re.VERBOSE,
)
LONG_SCALE = join_words(word.text for word in SCALE_WORDS if len(word.text) > 1)
LETTER_SCALE = join_words(word.text for word in SCALE_WORDS if len(word.text) == 1)
# `M&A` is no scale.
SCALE = rf"(?:(?:{LONG_SCALE}|000s?){CLOSED}|(?:{LETTER_SCALE})(?![\w&]))"
UNIT = rf"""(?:
    [%\u2030] | {SCALE}
    | (?:per[ -]?cent|percentage|pct|ppt?s?|bps?|basis[ -]points?){CLOSED}
)"""
MARK = rf"(?:U\.?S\.?|(?-i:[A-Z]{{1,3}}))?[{CURRENCY_MARKS}]"
MARK_BEFORE_UNIT = rf"(?:{MARK}|USD|{CURRENCY_CODES}|dollars?)\ ?"
MONEY_WORD = rf"""(?:
    (?:(?:U\.S\.|(?-i:[A-Z])\w*)\ ){{0,2}}
    (?:USD|{CURRENCY_CODES}|{CURRENCY_NOUNS}|dollars?){CLOSED}
)"""
UNIT_NOTE = rf"""(?:in\ )?(?:
    (?:{MARK_BEFORE_UNIT})?{UNIT} | (?:{MONEY_WORD}|[{CURRENCY_MARKS}])[)\]]
)"""
# The look for the closing bracket comes first, so that a long run of open brackets stays cheap.
NOTE = rf"""(?:
    \((?=[^()]+\))(?!{UNIT_NOTE})[^()]*\)
    | \[(?=[^\[\]]+\])(?!{UNIT_NOTE})[^\[\]]*\]
)"""
FILL = rf"[^\w%\u2030.,;:!?()\[\]{CURRENCY_MARKS}]"
# What can stand between a number and its unit.
RUN_PART = rf"(?:{FILL}+|{NOTE}|[()\[\]_])"
READ_FLAGS = re.VERBOSE | re.IGNORECASE
NOTES = re.compile(NOTE, READ_FLAGS)
RUNS = re.compile(rf"{RUN_PART}++", READ_FLAGS)
# After a number with its own unit, `(b)` is a note.
RUNS_AFTER_UNIT = re.compile(rf"(?:\((?-i:[a-z])\)|{RUN_PART})++", READ_FLAGS)

FRACTION_WORD = r"""(?:half|halves|(?:
    third|quarter|fourth|fifth|sixth|seventh|eighth|ninth|tenth|hundredth|thousandth
)s?)"""
APPROXIMATION = r"(?:about|approximately|approx\.?|around|nearly|roughly|almost|over)"
JOINT_WORD = rf"""(?:(?:
    and|or|nor|to|from|through|thru|than|then|versus|vs\.?|against|compared\ (?:with|to)
    | (?:up|down)\ from|up\ to|but\ not|plus|minus|{APPROXIMATION}|(?:more|less)\ than
    | at\ (?:least|most)|as\ (?:much|many|high|low|little|few)\ as|only|either|both|between
){CLOSED})"""
CURRENCY_BEFORE = rf"(?:(?:{MARK}|U\.S\.|USD|{CURRENCY_CODES})\ ?)?"
BEFORE_DIGITS = rf"(?:{FILL}|[(\[{CURRENCY_MARKS}])*+"
# The text between two numbers of a list or a range.
JOINT = re.compile(
    rf"[,;]?{FILL}*+(?:{JOINT_WORD}{FILL}*+)*+{CURRENCY_BEFORE}{BEFORE_DIGITS}", READ_FLAGS
)
# `$5 (or $6 million)`. In `$1.25 (12% more)` the note says something else.
NOTE_JOINT = re.compile(
    rf"\ ?(?:\((?:{JOINT_WORD}\ ?)++|-\ ?\(){CURRENCY_BEFORE}{BEFORE_DIGITS}", READ_FLAGS
)
RANGE_END = re.compile(
    rf"""
    (?:(?:^|[ )\]])(?<!\bup\ )(?<!\bcompared\ )(?:to|through|thru)\ (?:{APPROXIMATION}\ )*|-\ ?)
    {CURRENCY_BEFORE}[$(\[-]*\Z
    """,
    READ_FLAGS,
)
RUN_ON = re.compile(
    rf"""(?:
        {FILL}+ | {NOTE} | [()\[\].,;%_{CURRENCY_MARKS}] | \d+ | {JOINT_WORD}
        | (?:{LONG_SCALE}|USD|dollars){CLOSED}
    )*+""",
    READ_FLAGS,
)
UNIT_AFTER = re.compile(rf",?[ (\[-]*(?:in\ )?(?:{MARK_BEFORE_UNIT})?{UNIT}", READ_FLAGS)
HALF_AFTER = re.compile(
    rf"and\ (?:half|(?:an?|one|two|three)[ -]{FRACTION_WORD}){CLOSED}", READ_FLAGS
)
WORDY_UNIT = re.compile(
    rf"""
    (?:(?!per{CLOSED})[^\W\d_]+[ -]){{1,2}}
    (?:(?:percentage|basis)[ -]points?|percent|(?:{FULL_SCALE})s?){CLOSED}
    """,
    READ_FLAGS,
)
PER_RATE = re.compile(
    rf"per[ -](?:\d|(?:(?:a\ )?hundred|mille?|ten|{FULL_SCALE}){CLOSED})", READ_FLAGS
)
CURRENCY_AFTER = re.compile(rf"(?:(?:in|of)\ )?(?:{MONEY_WORD}|{MARK}(?![\d(.-]))", READ_FLAGS)
CURRENCY_NAME_BEFORE = re.compile(
    rf"(?:[{CURRENCY_MARKS}]|{OPEN}(?:{CURRENCY_CODES}|USD|Rs\.?))[ ()\[\]:-]*\Z", READ_FLAGS
)
FRACTION_BEFORE = re.compile(rf"(?:{OPEN}{FRACTION_WORD}|\d)\ of\ (?:a\ )?\Z", READ_FLAGS)
# After any other word, that word can be the thing counted: `$72 to 73 billion customers`.
AMOUNT_END = re.compile(
    rf"""
    \Z | [.,;:!?$] | (?:
        in|for|from|by|at|during|on|as|to|and|or|but|with|versus|compared|per|this|last|next|there
        | before|after|through|over|under|due|while|respectively|annually|is|was|are|were|will
    ){CLOSED}
    """,
    READ_FLAGS,
)
NOTE_MARK = re.compile(r"[(\[]\d+(?:(?:, ?| )\d+)*[)\]]")
FACTOR = r"(?<![\d.,])\.?\d[\d.,]*+\ ?[xX\u00d7*\u00b7]\ ?"
# Digits that belong together. A number that covers a whole match is read in full.
PARTS = (
    # `1 234` can be one number or two.
    re.compile(rf"{OPEN}(?<!\d[.,])\d{{1,3}}(?:,\d{{3}})*(?: \d{{3}})+(?!\d)(?:[.,]\d+)*"),
    # The possessive loop must stay: else `85, 102, 118 and 120` gives back 118 and matches.
    re.compile(
        rf"{OPEN}(?<!\d[.,])(?<!\d, )\d{{1,3}}(?: ?, \d{{3}})++(?!\d)"
        rf"(?!,? ?(?:(?:and|or|nor|to){CLOSED}|&|\d))"
    ),
    # Each separator that is not named here is refused.
    re.compile(
        rf"{OPEN}(?:\d+[ -](?=\d+/\d+(?![\d/])))?\d+"
        rf"(?:(?:[^\w\s:;|()\[\]{CURRENCY_MARKS}%-]|_)\d+)++"
    ),
    re.compile(rf"{OPEN}(?:{FACTOR})?\d+ ?\^ ?[-+]?\d+"),
    re.compile(rf"{OPEN}{FACTOR}10(?!\d|[.,]\d)(?:-\d+)?"),
    re.compile(rf"{OPEN}\d+ [.,]\d+"),
)
NOTE_MONEY = rf"""(?:
    (?:U\.?S\.?\ ?)?(?:
        [{CURRENCY_MARKS}] | {DOLLAR_PLACES}
        | (?:shares|USD|{CURRENCY_CODES}|{CURRENCY_NOUNS}|dollars){CLOSED}
    )
)"""
# A lone letter in brackets does not count: `(b)` and `401(k)` are no scale notes.
SCALE_NOTE = re.compile(
    rf"""
    {OPEN}in\ (?:{MARK_BEFORE_UNIT})?(?:(?:{FULL_SCALE})s|000s?){CLOSED}(?!\ of\ (?!{NOTE_MONEY})\w)
    | {OPEN}in\ (?:%|(?:percent|percentage\ points|basis\ points|bps){CLOSED})
    | {OPEN}(?:{FULL_SCALE})s\ of\ {NOTE_MONEY}
    | (?<![\w.,])000s{CLOSED}
    | (?:[{CURRENCY_MARKS}]|{OPEN}(?:USD|{CURRENCY_CODES}))\ ?(?:in\ )?{SCALE}
    | [(\[](?:in\ (?:{MARK_BEFORE_UNIT})?{SCALE}|(?:{LONG_SCALE}|%|percent|bps))\ ?[)\],;]
    """,
    READ_FLAGS,
)
PER_SHARE = re.compile(rf"\ (?:per|a)\ (?:\w+[ -]){{0,2}}share{CLOSED}", READ_FLAGS)
US_DOLLAR = re.compile(r"(?:(?<![^\W\d_])|(?<=(?<![^\W\d_])US))\$")
CLAIM_VALUE = re.compile(rf"[+-]?(?P<bare>{PLAIN})|\([+-]?(?P<enclosed>{PLAIN})\)")
RANGE_JOINT = re.compile(r" (?:to|through|thru)(?: about| approximately)? |-| - ")
DATE = re.compile(r"(?<![\d/-])(?:\d{1,2}/\d{1,2}/(?:\d{4}|\d\d)|\d{4}-\d\d-\d\d)(?![\d/-])")
LABEL_BEFORE = re.compile(
    rf"""
    {OPEN}(?:
        (?:jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\.?
        | january|february|march|april|may|june|july|august|september|october|november|december
        | (?:note|item|section|exhibit|page|part|table|schedule|article|chapter|figure|footnote)s?
        | appendix|annex|rules?|forms?|no\.
    )\ \Z
    """,
    re.VERBOSE | re.IGNORECASE,
)
# The text before the quote, and after the list or notes that run on from it, that the check reads.
CONTEXT_CHARS = 400
# NFKC sorts a run of combining marks in quadratic time.
LONG_MARKS = re.compile(r"[^\w\s\x00-\x7f]{30,}")
PIECE_CHARS = 1000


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


class Piece(NamedTuple):
    raw: str  # A word of the source, or a part of a long word.
    start: int  # Its offset in the source.
    at: int  # Its offset in the normalised source.


class Reading(NamedTuple):
    own: NumberToken  # What the number itself shows.
    token: NumberToken  # After range sharing. It differs from `own` if a unit is inherited.
    at: int  # The offset of the first digit.
    stop: int  # The end of the notes and marks after the number.
    next: int | None  # The index of the number that a joint leads to.


class Shown(NamedTuple):
    """What a number, or one that it leads to, shows after its digits."""

    unit: bool
    currency: bool
    foreign_dollar: bool


def sort_marks(match: re.Match[str]) -> str:
    """Put each group of combining marks in canonical order, which leaves NFKC nothing to sort."""
    groups = groupby(match[0], key=lambda char: unicodedata.combining(char) > 0)
    return "".join(
        "".join(sorted(group, key=unicodedata.combining) if is_marks else group)
        for is_marks, group in groups
    )


def normalise(text: str) -> str:
    """Unify the Unicode form, quote marks, dashes and whitespace, and drop format characters.

    Superscript, subscript, circled, parenthesised and full-stop digits are dropped too, because
    they are footnote marks. A space separates a digit from a vulgar fraction: `2 1/2`, with
    U+2044 as the slash. Keep the case.
    """
    # NFKC splits U+2033, turns a footnote mark into a digit and joins `2` to a vulgar fraction.
    text = MIXED_FRACTION.sub(" ", text.translate(CLEAN))
    # NFKC gives a mapped dash for some compatibility forms.
    text = unicodedata.normalize("NFKC", LONG_MARKS.sub(sort_marks, text)).translate(CLEAN)
    return " ".join(text.split())


def is_mark(char: str) -> bool:
    return unicodedata.combining(unicodedata.normalize("NFKD", char)[0]) > 0


def get_gap(held: str, char: str) -> str | None:
    """Return what `normalise` leaves between the two, or None if they belong together.

    A combining mark belongs to the character before it, also when no composed form exists.
    """
    if is_mark(char):
        return None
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


def is_border(word: str, cut: int) -> bool:
    """Tell if `normalise` treats the two sides of `cut` separately and leaves no gap."""
    char = word[cut]
    if is_mark(char) or not normalise(char) or not normalise(word[cut - 1]):
        return False
    # A Hangul syllable composes from three characters.
    before = word[cut - 3 : cut]
    return normalise(before + char) == normalise(before) + normalise(char)


def split_word(word: str) -> list[str]:
    """Cut a long word into parts that `normalise` treats separately."""
    if word.isascii():
        return [word]
    parts: list[str] = []
    start, cut = 0, PIECE_CHARS
    while cut < len(word):
        if is_border(word, cut):
            parts.append(word[start:cut])
            start, cut = cut, cut + PIECE_CHARS
        else:
            cut += 1
    return [*parts, word[start:]]


def split_source(source: str) -> tuple[list[Piece], str]:
    """Return the pieces of `source` that `normalise` does not drop, and the normalised source."""
    pieces: list[Piece] = []
    texts: list[str] = []
    size = 0
    for word in re.finditer(r"\S+", source):
        start, gap = word.start(), " " if pieces else ""
        parts = [word[0]] if len(word[0]) <= PIECE_CHARS else split_word(word[0])
        for raw in parts:
            text = raw if raw.isascii() else normalise(raw)
            if text:
                pieces.append(Piece(raw, start, size + len(gap)))
                texts.append(gap + text)
                size += len(gap) + len(text)
                gap = ""
            start += len(raw)
    return pieces, "".join(texts)


def locate(wanted: str, source: str) -> Match | None:
    """Find a normalised quote in `source` as given."""
    if not wanted:
        return None
    pieces, normal = split_source(source)
    offsets = [piece.at for piece in pieces]
    # Many rejected matches can lie in one piece.
    get_cuts = cache(find_cuts)
    at = normal.find(wanted)
    while at >= 0:
        stop = at + len(wanted)
        first = pieces[bisect_right(offsets, at) - 1]
        last = pieces[bisect_left(offsets, stop) - 1]
        start, end = at - first.at, stop - last.at
        if not first.raw.isascii():
            start = get_cuts(first.raw)[0].get(start)
        if not last.raw.isascii():
            end = get_cuts(last.raw)[1].get(end)
        if start is not None and end is not None:
            return Match(normal[:at], normal[stop:], first.start + start, last.start + end)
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


def is_foreign(text: str, start: int, end: int) -> bool:
    """Tell if a name next to the amount at `start` to `end` makes it another currency."""
    before = FOREIGN_BEFORE.search(text, max(start - LOOK_BACK, 0), start)
    return bool(before or FOREIGN_AFTER.match(text, end))


def read_token(match: re.Match[str]) -> NumberToken:
    value = read_value(match["digits"])
    dollar = match.start("outer_dollar" if match["outer_dollar"] else "dollar")
    has_dollar = (
        match["dollars"]
        or match["scaled_dollars"]
        or (dollar >= 0 and US_DOLLAR.match(match.string, dollar))
    )
    return NumberToken(
        text=match["digits"],
        # `-value` would round to the 28 digits of the decimal context.
        value=value.copy_negate()
        if match["parenthesis"] or match["minus"] or match["inner_minus"]
        else value,
        decimals=len(f"{value:f}".partition(".")[2]),
        scale=SCALES[match["scale"].lstrip(" -").lower()] if match["scale"] else "one",
        currency=bool(has_dollar) and not is_foreign(match.string, *match.span()),
        percent=match["percent"] is not None,
        bps=match["bps"] is not None,
        start=match.start(),
        end=match.end(),
    )


def is_range(text: str, first: NumberToken, second: NumberToken) -> bool:
    joint = text[first.end : second.start]
    if joint == " and ":
        return text[max(first.start - len("between "), 0) : first.start].lower() == "between "
    return RANGE_JOINT.fullmatch(joint) is not None


def is_rate(token: NumberToken) -> bool:
    return token.percent or token.bps


def is_year(token: NumberToken) -> bool:
    """Tell if the number can be a year. A rate is for the caller to exclude."""
    has_unit = token.scale != "one" or token.currency
    return len(token.text) == 4 and 1900 <= token.value <= 2100 and not has_unit


def stands_alone(text: str, token: NumberToken, date_ends: Collection[int]) -> bool:
    """Tell if the number is a year, the end of a date, or the number of a day or a label."""
    before = LABEL_BEFORE.search(text, max(token.start - LOOK_BACK, 0), token.start)
    return is_year(token) or token.end in date_ends or before is not None


def has_dollar_sign(text: str, token: NumberToken) -> bool:
    return "$" in text[token.start : token.end]


def share_units(text: str, first: NumberToken, second: NumberToken, alone: bool) -> None:
    """Give each number of the range `first` to `second` the unit that only the other one shows.

    A first number that stands alone takes no unit. If one `$` is not a US dollar, no `$` is.
    """
    first_dollar, second_dollar = has_dollar_sign(text, first), has_dollar_sign(text, second)
    trailing_unit = is_rate(first) or (first.currency and not first_dollar)
    own_scale = first.scale != "one"
    if not own_scale and not trailing_unit and not alone:
        if first_dollar:
            first.scale = second.scale
        elif not second_dollar:
            first.scale, first.currency = second.scale, second.currency
            first.percent, first.bps = second.percent, second.bps
    if first_dollar and not first.currency:
        second.currency = False
    elif first_dollar and second_dollar:
        first.currency = second.currency
    elif first_dollar and not is_rate(second) and not is_year(second):
        second.currency = second.currency or not own_scale or second.scale != "one"


def read_tokens(text: str) -> list[NumberToken]:
    return [read_token(match) for match in NUMBER.finditer(text) if match["digits"]]


def share_ranges(text: str, tokens: Sequence[NumberToken]) -> list[NumberToken]:
    """Return copies of the tokens, in which the two numbers of each range share their units."""
    shared = [token.model_copy() for token in tokens]
    date_ends = {match.end() for match in DATE.finditer(text)}
    for first, second in pairwise(shared):
        if is_range(text, first, second):
            share_units(text, first, second, stands_alone(text, first, date_ends))
    return shared


def find_numbers(text: str) -> list[NumberToken]:
    """Read the numbers of `normalise(text)`, not of `text` as given."""
    text = normalise(text)
    return share_ranges(text, read_tokens(text))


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


def is_bare(token: NumberToken) -> bool:
    return token.scale == "one" and not is_rate(token)


def has_trailing_currency(text: str, token: NumberToken) -> bool:
    return token.currency and not has_dollar_sign(text, token)


def find_spans(pattern: re.Pattern[str], text: str) -> list[tuple[int, int]]:
    return [match.span() for match in pattern.finditer(text)]


def find_stops(text: str, tokens: Sequence[NumberToken]) -> list[int]:
    """Return for each token the end of the notes and marks after it.

    One scan finds all runs. A scan per number would be quadratic on `(1)(2)(3)`.
    """
    notes = find_spans(NOTES, text)
    runs, runs_after_unit = find_spans(RUNS, text), find_spans(RUNS_AFTER_UNIT, text)
    stops: list[int] = []
    for token in tokens:
        stop = token.end
        note = bisect_left(notes, (stop, 0)) - 1
        note_end = notes[note][1] if note >= 0 else 0
        if stop < note_end:
            rest = RUNS.match(text, stop, note_end)
            stop = rest.end() if rest else stop
        if stop >= note_end:
            spans = runs if is_bare(token) else runs_after_unit
            run = bisect_right(spans, (stop, len(text))) - 1
            stop = max(stop, spans[run][1]) if run >= 0 else stop
        stops.append(stop)
    return stops


def find_next(
    text: str, tokens: Sequence[NumberToken], starts: Sequence[int], stops: Sequence[int]
) -> list[int | None]:
    """Return for each number the index of the number that a joint leads to."""
    # Thousands of notes can end at one stop, before one long joint.
    leads: dict[int, int | None] = {}
    found: list[int | None] = []
    for index, (token, stop) in enumerate(zip(tokens, stops, strict=True)):
        after = index + 1
        if after < len(starts) and NOTE_JOINT.fullmatch(text, token.end, starts[after]):
            found.append(after)
            continue
        if stop not in leads:
            other = bisect_left(starts, stop)
            is_joined = other < len(starts) and JOINT.fullmatch(text, stop, starts[other])
            leads[stop] = other if is_joined else None
        found.append(leads[stop])
    return found


def read_all(text: str) -> list[Reading]:
    own = read_tokens(text)
    starts = [text.index(token.text, token.start) for token in own]
    stops = find_stops(text, own)
    links = find_next(text, own, starts, stops)
    return list(map(Reading, own, share_ranges(text, own), starts, stops, links))


def find_parts(text: str, readings: Sequence[Reading]) -> set[int]:
    """Return the offsets that lie in a number, power or fraction that no token reads in full."""
    starts = [reading.at for reading in readings]
    dates = {match.start() for match in DATE.finditer(text)}
    offsets: set[int] = set()
    for pattern in PARTS:
        for match in pattern.finditer(text):
            index = bisect_right(starts, match.start()) - 1
            end = starts[index] + len(readings[index].own.text) if index >= 0 else 0
            if match.end() > end and match.start() not in dates:
                offsets.update(range(*match.span()))
    return offsets


def find_note_marks(text: str, readings: Sequence[Reading]) -> set[int]:
    """Return the first offset of each number that is a footnote mark, not an amount.

    That is a number alone in brackets, if it has one or two digits and no unit, or if it stands
    between another number and the text that the other number leads to.
    """
    marks = find_spans(NOTE_MARK, text)
    found: set[int] = set()
    passed = 0
    for own, _, at, stop, _ in readings:
        index = bisect_left(marks, (at, 0)) - 1
        is_alone = index >= 0 and at < marks[index][1]
        is_short = len(own.text) <= 2 and is_bare(own) and not own.currency
        if is_alone and (at < passed or is_short):
            found.add(at)
        passed = max(passed, stop)
    return found


def has_unread_unit(text: str, reading: Reading) -> bool:
    own, stop = reading.own, reading.stop
    return bool(
        UNIT_AFTER.match(text, stop)
        or (not is_rate(own) and HALF_AFTER.match(text, stop))
        or (is_bare(own) and WORDY_UNIT.match(text, stop))
        or (is_bare(own) and not own.currency and PER_RATE.match(text, stop))
    )


def has_unread_currency(text: str, reading: Reading) -> bool:
    """Tell if the text names a currency for the number that the token does not hold."""
    own, stop = reading.own, reading.stop
    if is_rate(own):
        return False
    if own.currency:
        return FOREIGN_AFTER.match(text, stop) is not None
    return bool(
        has_dollar_sign(text, own)
        or FOREIGN_AFTER.match(text, stop)
        or CURRENCY_AFTER.match(text, stop)
        or CURRENCY_NAME_BEFORE.search(text, max(own.start - LOOK_BACK, 0), own.start)
    )


def is_fraction_base(text: str, own: NumberToken) -> bool:
    """Tell if the number is the 1% of `one-half of 1%`."""
    before = FRACTION_BEFORE.search(text, max(own.start - LOOK_BACK, 0), own.start)
    return is_rate(own) and before is not None


def get_shown(text: str, reading: Reading, is_unread: bool, after: Shown) -> Shown:
    """Return what the number shows after its digits. `after` is the same for the next number.

    `is_unread` is the result of `has_unread_unit`.
    """
    own, stop = reading.own, reading.stop
    foreign = FOREIGN_AFTER.match(text, stop) is not None
    currency = (
        has_trailing_currency(text, own) or foreign or CURRENCY_AFTER.match(text, stop) is not None
    )
    return Shown(
        unit=not is_bare(own) or currency or is_unread or after.unit,
        currency=currency or after.currency,
        foreign_dollar=(foreign and has_dollar_sign(text, own)) or after.foreign_dollar,
    )


def leads_to_unit(text: str, reading: Reading, after: Shown) -> bool:
    """Tell if a list or range shows further on a unit that can be the unit of this number too."""
    token = reading.token
    if is_rate(token):
        return False
    if token.currency:
        needs_scale = token.scale == "one" and not has_trailing_currency(text, token)
        return (needs_scale and after.unit) or (
            has_dollar_sign(text, token) and after.foreign_dollar
        )
    return after.currency or (token.scale == "one" and after.unit)


def is_larger_first(first: Reading, second: Reading) -> bool:
    """Tell if the scale taken from the second number of the range makes the first one larger."""
    is_shared = first.token.scale != first.own.scale
    return is_shared and first.own.value.copy_abs() > second.own.value.copy_abs()


def follows_money(text: str, first: Reading, second: Reading) -> bool:
    """Tell if the second number can be an amount of the currency before it, or a count.

    `first` is a currency amount, or follows one. `$72 to 73 billion` is certain only if no word
    follows that can be the thing counted.
    """
    own = second.own
    if own.currency or is_rate(own) or is_year(own):
        return False
    is_end = AMOUNT_END.match(text, second.stop) is not None
    joint = text[max(first.own.end, second.at - LOOK_BACK) : second.at]
    if not (is_range(text, first.own, own) or RANGE_END.search(joint)):
        return is_end
    takes_dollar = second.token.currency and first.own.scale == "one" and own.scale != "one"
    return not (takes_dollar and is_end)


def find_money_followers(
    text: str, readings: Sequence[Reading], unread_currency: Sequence[bool]
) -> set[int]:
    """Return the index of each number that `follows_money`."""
    after_money: set[int] = set()
    refused: set[int] = set()
    for index, reading in enumerate(readings):
        if reading.next is None or is_rate(reading.own):
            continue
        if reading.own.currency or unread_currency[index] or index in after_money:
            after_money.add(reading.next)
            if follows_money(text, reading, readings[reading.next]):
                refused.add(reading.next)
    return refused


def find_sure_numbers(text: str) -> list[NumberToken]:
    """Return the numbers of the normalised `text` whose value, scale and unit are certain.

    The tokens are those of `find_numbers`. A number is left out if the text can show a digit,
    scale, unit or currency for it that its token does not hold.
    """
    readings = read_all(text)
    parts, marks = find_parts(text, readings), find_note_marks(text, readings)
    unread_currency = [has_unread_currency(text, reading) for reading in readings]
    followers = find_money_followers(text, readings, unread_currency)
    nothing = Shown(unit=False, currency=False, foreign_dollar=False)
    shown = [nothing] * len(readings)
    refused = [False] * len(readings)
    # A number needs the result of the number that it leads to, which always stands to its right.
    for index in reversed(range(len(readings))):
        reading = readings[index]
        after = nothing if reading.next is None else shown[reading.next]
        is_unread = has_unread_unit(text, reading)
        shown[index] = get_shown(text, reading, is_unread, after)
        refused[index] = (
            is_unread
            or unread_currency[index]
            or reading.at in parts
            or reading.at in marks
            or index in followers
            or is_fraction_base(text, reading.own)
            or leads_to_unit(text, reading, after)
            or (
                reading.next is not None
                and reading.token != reading.own
                and (refused[reading.next] or is_larger_first(reading, readings[reading.next]))
            )
        )
    return [reading.token for reading, is_out in zip(readings, refused, strict=True) if not is_out]


def get_context(wanted: str, match: Match) -> tuple[str, str]:
    """Return the text on each side of the quote that can change how its numbers read."""
    start = 0
    for opening, closing in ("()", "[]"):
        if wanted.rfind(opening) > wanted.rfind(closing):
            start = max(start, match.after.find(closing) + 1)
    run = RUN_ON.match(match.after, start)
    end = run.end() if run else start
    return match.before[-CONTEXT_CHARS:], match.after[: end + CONTEXT_CHARS]


def find_whole_numbers(wanted: str, match: Match) -> list[NumberToken]:
    """Return the numbers of the quote that the source reads in full, and the same way, there."""
    before, after = get_context(wanted, match)
    in_source = {
        token.start - len(before): token for token in find_sure_numbers(f"{before}{wanted}{after}")
    }
    return [
        token
        for token in find_numbers(wanted)
        if (whole := in_source.get(token.start))
        and whole.model_copy(update={"start": token.start, "end": whole.end - len(before)}) == token
    ]


def touches_table_row(source: str, match: Match) -> bool:
    first = source.rfind("\n", 0, match.start) + 1
    last = source.find("\n", match.end)
    return "|" in source[first : last if last >= 0 else None]


def drop_bare_numbers(
    tokens: Sequence[NumberToken], wanted: str, source: str, match: Match
) -> list[NumberToken]:
    """Leave out each number without a scale or rate if a header or a note can give it one.

    That is the case in a table row, and if the source holds a note such as `(in millions)`.
    Outside a table row, a dollar amount per share is certain.
    """
    text = f"{match.before}{wanted}{match.after}"
    in_row = touches_table_row(source, match)
    if not in_row and not SCALE_NOTE.search(text):
        return list(tokens)
    return [
        token
        for token in tokens
        if not is_bare(token)
        or (not in_row and token.currency and PER_SHARE.match(text, len(match.before) + token.end))
    ]


def check_quote(
    quote: str,
    source: str,
    numbers: Sequence[NumberClaim] = (),
    min_chars: int = 20,
) -> QuoteCheck:
    """Check the quote against `source`, then the numbers against the quote.

    Each claim in `numbers` must match a number of the quote that the quote does not cut.
    A number that `find_sure_numbers` or `drop_bare_numbers` leaves out matches no claim.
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
    knows_bare = False
    for claim in numbers:
        found = match_number(claim, tokens)
        # The search for a scale note reads the whole source, so it runs only if a claim needs it.
        if not knows_bare and isinstance(found, NumberToken) and is_bare(found):
            tokens, knows_bare = drop_bare_numbers(tokens, wanted, source, match), True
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
