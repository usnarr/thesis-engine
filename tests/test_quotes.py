import random
import re
import time
from decimal import Decimal
from typing import NamedTuple

import pytest

from thesischeck.quotes import (
    NumberClaim,
    NumberToken,
    QuoteReason,
    Scale,
    Unit,
    check_quote,
    contains_term,
    find_numbers,
    find_quote,
    match_number,
    normalise,
)

SOURCE = "Revenue for the first quarter of fiscal 2026 was $43.0 billion, up 12% from a year ago."
QUOTE = "first quarter of fiscal 2026 was $43.0 billion"
SEEDS = range(400)

DELETED = "\u00ad\u200b\u200c\u200d\ufeff"
SINGLE_QUOTES = "\u2018\u2019\u201a\u2032"
DOUBLE_QUOTES = "\u201c\u201d\u201e\u2033"
DASHES = "\u2010\u2011\u2012\u2013\u2014\u2212"
SUPERSCRIPTS = "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"


def name_char(char: str) -> str:
    return f"U+{ord(char):04X}"


@pytest.mark.parametrize("char", DELETED, ids=name_char)
def test_deletes_the_character_when_it_is_invisible(char: str):
    assert normalise(f"rev{char}enue") == "revenue"


@pytest.mark.parametrize(
    ("char", "expected"),
    [
        pytest.param(char, expected, id=name_char(char))
        for chars, expected in ((SINGLE_QUOTES, "'"), (DOUBLE_QUOTES, '"'), (DASHES, "-"))
        for char in chars
    ],
)
def test_maps_the_character_to_ascii_when_it_is_a_quote_mark_or_dash(char: str, expected: str):
    assert normalise(f"a{char}b") == f"a{expected}b"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("a \t\r\n\u00a0\u2003\u3000b", "a b", id="run"),
        pytest.param("\n a b\u00a0", "a b", id="both-ends"),
        pytest.param("a \u200b b", "a b", id="deleted-character-inside-run"),
        pytest.param(" \n\u200b\t", "", id="nothing-visible"),
    ],
)
def test_leaves_single_inner_spaces_when_text_has_whitespace_runs(text: str, expected: str):
    assert normalise(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("\ufb01rst", "first", id="ligature"),
        pytest.param("\uff11\uff12\uff13", "123", id="full-width-digits"),
        pytest.param("cafe\u0301", "caf\u00e9", id="decomposed-accent"),
        pytest.param("cafe\u200b\u0301", "caf\u00e9", id="accent-after-zero-width-space"),
        pytest.param("a\ufe58b", "a-b", id="compatibility-form-of-a-mapped-dash"),
    ],
)
def test_gives_the_compatibility_form_when_text_has_variants(text: str, expected: str):
    assert normalise(text) == expected


def test_keeps_case_punctuation_and_letters_when_text_is_plain():
    text = 'Intel\'s "Q3" (R&D) cost: $1,234.5/unit; up 5%-6%? Yes! \u00e9\u00df\u0141'

    assert normalise(text) == text


@pytest.mark.parametrize("char", SUPERSCRIPTS, ids=name_char)
def test_deletes_a_superscript_digit_when_it_follows_a_number(char: str):
    assert normalise(f"$43.0{char} billion") == "$43.0 billion"


def test_changes_nothing_more_when_applied_twice():
    alphabet = [
        *"aeE12.,-'\"$ \t\n",
        *DELETED,
        *SINGLE_QUOTES,
        *DOUBLE_QUOTES,
        *DASHES,
        *SUPERSCRIPTS,
        *"\u0301\u0327\u00a0\u2003\u00e9\ufb01\uff11\ufe58\u2026\u2122\u00bd",
    ]
    rng = random.Random(20)
    for _ in range(5000):
        text = "".join(rng.choices(alphabet, k=rng.randint(0, 12)))
        once = normalise(text)
        assert not set(once) & set(DELETED + SUPERSCRIPTS + "\u00a0\t\n"), ascii(text)
        assert normalise(once) == once, ascii(text)


# Each piece is one unit of the source: its raw form and the form it has after `normalise`.
PIECES = [
    ("a", "a"),
    ("b", "b"),
    ("f", "f"),
    ("i", "i"),
    ("A", "A"),
    ("4", "4"),
    ("\ufb01", "fi"),
    ("\uff14", "4"),
    ("\u00e9", "\u00e9"),
    ("e\u0301", "\u00e9"),
    ("e\u200b\u0301", "\u00e9"),
    ("'", "'"),
    ("\u2019", "'"),
    ("\u2033", '"'),
    ("\u2014", "-"),
    ("-", "-"),
    ("\u00ad", ""),
    ("\u200b", ""),
    ("\u00b9", ""),
    (" ", " "),
    ("\u00a0", " "),
    ("\t", " "),
    ("\r\n", " "),
]


class Char(NamedTuple):
    char: str
    start: int
    end: int
    first: bool
    last: bool


def build_source(rng: random.Random) -> tuple[str, list[Char]]:
    """Return a random source and, per normalised character, the source piece it comes from."""
    source = ""
    chars: list[Char] = []
    for raw, normal in rng.choices(PIECES, k=rng.randint(1, 40)):
        start, end = len(source), len(source) + len(raw)
        source += raw
        if normal == " " and (not chars or chars[-1].char == " "):
            continue
        last = len(normal) - 1
        chars += [Char(c, start, end, i == 0, i == last) for i, c in enumerate(normal)]
    if chars and chars[-1].char == " ":
        chars.pop()
    return source, chars


def get_expected_span(quote: str, chars: list[Char]) -> tuple[int, int] | None:
    text = "".join(c.char for c in chars)
    for at in range(len(text) - len(quote) + 1):
        first, last = chars[at], chars[at + len(quote) - 1]
        if text.startswith(quote, at) and first.first and last.last:
            return first.start, last.end
    return None


def test_returns_the_shortest_first_span_when_sources_are_random():
    found = missed = 0
    for seed in range(4000):
        rng = random.Random(seed)
        source, chars = build_source(rng)
        text = "".join(c.char for c in chars)
        if not text:
            continue
        at = rng.randrange(len(text))
        quote = text[at : at + rng.randint(1, 8)].strip()
        if not quote:
            continue
        expected = get_expected_span(quote, chars)

        span = find_quote(quote, source)

        assert span == expected, (ascii(quote), ascii(source))
        if span is None:
            missed += 1
            continue
        found += 1
        assert normalise(source[span[0] : span[1]]) == quote
    assert found > 1000
    assert missed > 20


@pytest.mark.parametrize(
    ("quote", "source", "expected"),
    [
        pytest.param("was up", "it was up", (3, 9), id="plain"),
        pytest.param(" was\n up ", "it was up", (3, 9), id="quote-with-outer-whitespace"),
        pytest.param("was up", "it \u200bwas\t\tup\u00ad now", (4, 11), id="invisible-at-edges"),
        pytest.param("up", "up, up", (0, 2), id="two-matches"),
        pytest.param("Up", "up", None, id="other-case"),
        pytest.param("down", "it was up", None, id="absent"),
        pytest.param("irst", "\ufb01rst", None, id="starts-inside-a-ligature"),
        pytest.param("irst", "\ufb01rst irst", (5, 9), id="starts-inside-then-whole"),
        pytest.param("of", "o\ufb01", None, id="ends-inside-a-ligature"),
        pytest.param("of", "o\ufb01 of", (3, 5), id="ends-inside-then-whole"),
        pytest.param("cafe", "cafe\u0301", None, id="leaves-out-the-accent"),
    ],
)
def test_returns_the_span_only_when_the_match_covers_whole_characters(
    quote: str, source: str, expected: tuple[int, int] | None
):
    assert find_quote(quote, source) == expected


@pytest.mark.parametrize(
    "quote", ["", " \n\t", "\u200b\u00ad"], ids=["empty", "space", "invisible"]
)
def test_finds_no_quote_when_the_quote_is_empty_after_normalise(quote: str):
    assert find_quote(quote, SOURCE) is None


Flag = str | None


class Number(NamedTuple):
    digits: str
    value: str
    scale: Scale = "one"
    flag: Flag = None
    written: str | None = None  # The full expression. None leaves the exact span open.


def get_flags(token: NumberToken) -> set[str]:
    return {name for name in ("currency", "percent", "bps") if getattr(token, name)}


def check_numbers(text: str, expected: list[Number]) -> None:
    tokens = find_numbers(text)
    assert [(t.text, t.value, t.scale, get_flags(t)) for t in tokens] == [
        (n.digits, Decimal(n.value), n.scale, {n.flag} if n.flag else set()) for n in expected
    ]
    normal = normalise(text)
    for token, number in zip(tokens, expected, strict=True):
        written = normal[token.start : token.end]
        assert number.digits in written
        if number.written is not None:
            assert written == number.written


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "$1,234.5 million",
            [Number("1,234.5", "1234.5", "million", "currency", "$1,234.5 million")],
            id="thousands-separator",
        ),
        pytest.param(
            "(5.2)% and -5.2%",
            [
                Number("5.2", "-5.2", "one", "percent", "(5.2)%"),
                Number("5.2", "-5.2", "one", "percent", "-5.2%"),
            ],
            id="negative-percents",
        ),
        pytest.param(
            "10-12%",
            [
                Number("10", "10", "one", "percent", "10"),
                Number("12", "12", "one", "percent", "12%"),
            ],
            id="dash-range",
        ),
        pytest.param(
            "$43.0 to $45.0 billion",
            [
                Number("43.0", "43.0", "billion", "currency", "$43.0"),
                Number("45.0", "45.0", "billion", "currency", "$45.0 billion"),
            ],
            id="to-range",
        ),
        pytest.param(
            "between 72.0% and 73.0%",
            [
                Number("72.0", "72.0", "one", "percent", "72.0%"),
                Number("73.0", "73.0", "one", "percent", "73.0%"),
            ],
            id="between-range",
        ),
        pytest.param("Q3 FY2026 10-K", [Number("10", "10", written="10")], id="labels"),
        pytest.param(
            "$500M, $2.5B, 3 bn",
            [
                Number("500", "500", "million", "currency", "$500M"),
                Number("2.5", "2.5", "billion", "currency", "$2.5B"),
                Number("3", "3", "billion", None, "3 bn"),
            ],
            id="short-scales",
        ),
        pytest.param("2026.", [Number("2026", "2026", written="2026")], id="sentence-end"),
        pytest.param(
            "50 basis points",
            [Number("50", "50", "one", "bps", "50 basis points")],
            id="basis-points",
        ),
        pytest.param(
            "\uff11\uff12\uff13", [Number("123", "123", written="123")], id="full-width-digits"
        ),
        pytest.param(
            "1,23",
            [Number("1", "1", written="1"), Number("23", "23", written="23")],
            id="comma-without-a-group-of-three",
        ),
        pytest.param(
            "$1.25 per share",
            [Number("1.25", "1.25", "one", "currency", "$1.25")],
            id="per-share",
        ),
    ],
)
def test_reads_each_number_when_text_uses_filing_formats(text: str, expected: list[Number]):
    check_numbers(text, expected)


@pytest.mark.parametrize(
    ("text", "decimals"),
    [("$1,234.5 million", 1), ("2026.", 0), ("$1.25", 2), ("43.00%", 2), (".125", 3), ("1,234", 0)],
)
def test_counts_the_decimals_when_reading_a_number(text: str, decimals: int):
    assert [token.decimals for token in find_numbers(text)] == [decimals]


@pytest.mark.parametrize(
    ("text", "digits", "scale", "flag"),
    [
        ("5 thousand", "5", "thousand", None),
        ("5 MILLION", "5", "million", None),
        ("5 Billion", "5", "billion", None),
        ("5 trillion", "5", "trillion", None),
        ("$5K", "5", "thousand", "currency"),
        ("3 mn", "3", "million", None),
        ("3mn", "3", "million", None),
        ("43.0 billion dollars", "43.0", "billion", "currency"),
        ("43.0 billion USD", "43.0", "billion", "currency"),
        ("5 dollars", "5", "one", "currency"),
        ("7 percent", "7", "one", "percent"),
        ("1 percentage point", "1", "one", "percent"),
        ("2 percentage points", "2", "one", "percent"),
        ("1 basis point", "1", "one", "bps"),
        ("50 bps", "50", "one", "bps"),
    ],
)
def test_span_covers_the_full_expression_when_a_unit_follows(
    text: str, digits: str, scale: Scale, flag: Flag
):
    check_numbers(f"about {text} there", [Number(digits, digits, scale, flag, text)])


@pytest.mark.parametrize(
    "text",
    ["1.2e9", "43.04z", "1,234z", "12abc", "$500Mx", "$5mx", "H100", "5G", "1990s", "3rd", "Q3"],
)
def test_gives_no_number_when_a_letter_touches_the_digits(text: str):
    assert find_numbers(f"the {text} case") == []


@pytest.mark.parametrize("text", ["21\u20442", "\u00bd", "1\u20442"])
def test_gives_no_number_when_digits_touch_a_fraction_slash(text: str):
    assert find_numbers(f"about {text} there") == []


@pytest.mark.parametrize(
    ("text", "value", "flag"),
    [
        pytest.param("2\u00bd", "2.5", None, id="vulgar-half"),
        pytest.param("2\u00be", "2.75", None, id="vulgar-three-quarters"),
        pytest.param("2 1\u20442", "2.5", None, id="fraction-slash"),
        pytest.param("2\u00bd%", "2.5", "percent", id="percent"),
    ],
)
def test_gives_one_number_when_a_fraction_follows_a_whole_number(text: str, value: str, flag: Flag):
    full = f"about {text} there"

    (token,) = find_numbers(full)

    assert token.value == Decimal(value)
    assert token.scale == "one"
    assert get_flags(token) == ({flag} if flag else set())
    assert normalise(full)[token.start : token.end] == normalise(text)


@pytest.mark.parametrize(
    ("text", "number"),
    [
        pytest.param(
            "-$5.2 million",
            Number("5.2", "-5.2", "million", "currency", "-$5.2 million"),
            id="minus-before-dollar",
        ),
        pytest.param(
            "$-5.2 million",
            Number("5.2", "-5.2", "million", "currency", "$-5.2 million"),
            id="minus-after-dollar",
        ),
        pytest.param(
            "($5.2 million)",
            Number("5.2", "-5.2", "million", "currency", "($5.2 million)"),
            id="parentheses-around-all",
        ),
        pytest.param(
            "(5.2) million",
            Number("5.2", "-5.2", "million", None, "(5.2) million"),
            id="parentheses-around-digits",
        ),
        pytest.param(
            "\u22125.2%", Number("5.2", "-5.2", "one", "percent", "-5.2%"), id="minus-sign"
        ),
        pytest.param("(-5.2)", Number("5.2", "-5.2"), id="minus-in-parentheses"),
        pytest.param(
            "(up 5.2%)", Number("5.2", "5.2", "one", "percent", "5.2%"), id="words-in-parentheses"
        ),
        pytest.param("COVID-19", Number("19", "19", written="19"), id="hyphen-after-a-letter"),
        pytest.param("- 5.2", Number("5.2", "5.2", written="5.2"), id="dash-then-space"),
    ],
)
def test_reads_the_sign_when_a_number_has_a_minus_or_parentheses(text: str, number: Number):
    check_numbers(f"change {text} here", [number])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "rose 12% to $43.0 billion",
            [
                Number("12", "12", "one", "percent", "12%"),
                Number("43.0", "43.0", "billion", "currency", "$43.0 billion"),
            ],
            id="percent-then-dollars",
        ),
        pytest.param(
            "$500 million and 3 new stores",
            [
                Number("500", "500", "million", "currency", "$500 million"),
                Number("3", "3", written="3"),
            ],
            id="and-without-between",
        ),
        pytest.param(
            "72 and 73%",
            [Number("72", "72"), Number("73", "73", "one", "percent")],
            id="and-without-between-before-percent",
        ),
        pytest.param(
            "12 to $43.0 billion",
            [Number("12", "12"), Number("43.0", "43.0", "billion", "currency")],
            id="only-second-has-dollar",
        ),
        pytest.param(
            "5 million to 12%",
            [Number("5", "5", "million"), Number("12", "12", "one", "percent")],
            id="first-has-a-scale",
        ),
        pytest.param(
            "10 bps to 12%",
            [Number("10", "10", "one", "bps"), Number("12", "12", "one", "percent")],
            id="first-has-a-unit",
        ),
        pytest.param(
            "10 up to 12%",
            [Number("10", "10"), Number("12", "12", "one", "percent")],
            id="more-words-between",
        ),
    ],
)
def test_shares_no_unit_when_two_numbers_are_not_a_range(text: str, expected: list[Number]):
    check_numbers(text, expected)


@pytest.mark.parametrize(
    ("text", "scale", "flag"),
    [
        ("between 72 and 73%", "one", "percent"),
        ("72 to 73%", "one", "percent"),
        ("72 - 73%", "one", "percent"),
        ("72\u201373%", "one", "percent"),
        ("72 to 73 basis points", "one", "bps"),
        ("72 to 73 billion dollars", "billion", "currency"),
        ("$72 to 73 billion", "billion", "currency"),
        ("between $72 and 73 billion", "billion", "currency"),
    ],
)
def test_shares_the_unit_when_two_numbers_are_a_range(text: str, scale: Scale, flag: Flag):
    check_numbers(text, [Number("72", "72", scale, flag), Number("73", "73", scale, flag)])


def test_second_number_takes_no_dollar_when_it_is_a_percent():
    tokens = find_numbers("$5 to 12%")

    assert [token.text for token in tokens] == ["5", "12"]
    assert get_flags(tokens[1]) == {"percent"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "in 2026 to 12%",
            [Number("2026", "2026"), Number("12", "12", "one", "percent")],
            id="year",
        ),
        pytest.param(
            "1900 to 12%",
            [Number("1900", "1900"), Number("12", "12", "one", "percent")],
            id="first-year",
        ),
        pytest.param(
            "2100 to 12%",
            [Number("2100", "2100"), Number("12", "12", "one", "percent")],
            id="last-year",
        ),
        pytest.param(
            "1899 to 1950%",
            [Number("1899", "1899", "one", "percent"), Number("1950", "1950", "one", "percent")],
            id="before-the-first-year",
        ),
        pytest.param(
            "2101 to 2200%",
            [Number("2101", "2101", "one", "percent"), Number("2200", "2200", "one", "percent")],
            id="after-the-last-year",
        ),
        pytest.param(
            "$43.0 to 2026",
            [Number("43.0", "43.0", "one", "currency"), Number("2026", "2026")],
            id="year-as-second-number",
        ),
        pytest.param(
            "$2000 to $2100 million",
            [
                Number("2000", "2000", "million", "currency"),
                Number("2100", "2100", "million", "currency"),
            ],
            id="dollar-amount",
        ),
    ],
)
def test_year_takes_no_unit_when_it_stands_in_a_range(text: str, expected: list[Number]):
    check_numbers(text, expected)


@pytest.mark.parametrize(
    ("text", "number"),
    [
        pytest.param("35x", Number("35", "35"), id="35x"),
        pytest.param("50bps", Number("50", "50", "one", "bps", "50bps"), id="50bps"),
        pytest.param(
            "43.0billion", Number("43.0", "43.0", "billion", None, "43.0billion"), id="43.0billion"
        ),
        pytest.param("$5m", Number("5", "5", "million", "currency", "$5m"), id="$5m"),
        pytest.param("$5bn", Number("5", "5", "billion", "currency", "$5bn"), id="$5bn"),
        pytest.param("$5k", Number("5", "5", "thousand", "currency", "$5k"), id="$5k"),
        pytest.param("5mm", Number("5", "5", written="5"), id="5mm"),
        pytest.param("3 mm", Number("3", "3", written="3"), id="3 mm"),
        pytest.param("3 tn", Number("3", "3", written="3"), id="3 tn"),
        pytest.param("3tn", Number("3", "3", written="3"), id="3tn"),
        pytest.param("5m", Number("5", "5"), id="5m"),
        pytest.param("$5 m", Number("5", "5", "one", "currency", "$5"), id="$5 m"),
        pytest.param("$5 M", Number("5", "5", "one", "currency", "$5"), id="$5 M"),
        pytest.param("3 BN", Number("3", "3", written="3"), id="3 BN"),
        pytest.param("3 millionaires", Number("3", "3", written="3"), id="3 millionaires"),
    ],
)
def test_reads_a_suffix_only_when_it_is_a_known_unit_or_scale(text: str, number: Number):
    check_numbers(f"about {text} there", [number])


@pytest.mark.parametrize(
    ("text", "number"),
    [
        pytest.param("C$5 million", Number("5", "5", "million"), id="C$5 million"),
        pytest.param("HK$5 million", Number("5", "5", "million"), id="HK$5 million"),
        pytest.param("US$5 million", Number("5", "5", "million", "currency"), id="US$5 million"),
        pytest.param(
            "\u20ac43.0 billion", Number("43.0", "43.0", "billion", None, "43.0 billion"), id="euro"
        ),
        pytest.param("$ 43.0", Number("43.0", "43.0", written="43.0"), id="$ 43.0"),
        pytest.param("5 %", Number("5", "5", written="5"), id="5 %"),
    ],
)
def test_sets_the_flag_only_when_the_us_dollar_or_percent_sign_is_attached(
    text: str, number: Number
):
    check_numbers(f"about {text} there", [number])


def test_gives_three_positive_numbers_when_text_is_an_iso_date():
    check_numbers(
        "2026-12-27",
        [
            Number("2026", "2026", written="2026"),
            Number("12", "12", written="12"),
            Number("27", "27", written="27"),
        ],
    )


def test_reads_the_value_when_digits_are_arabic():
    assert [token.value for token in find_numbers("about \u0664\u0663 there")] == [Decimal(43)]


NUMBER_PIECES = ("7", "43", "2026", "1,234", "1,234,567", "43.0", "1,234.5", "1,23")
GLUE = (
    *(" ", "-", "/", ":", "; ", "(", ")", " $", "% ", " to ", " and ", " million ", "bps "),
    *("a", "x", "x ", "K", "M ", "m ", "s ", "e", " Q", " FY", "; 1\u20442; "),
)


def test_covers_every_digit_when_no_letter_or_fraction_slash_touches_it():
    covered = 0
    for seed in SEEDS:
        rng = random.Random(seed)
        text = "".join(
            rng.choice(NUMBER_PIECES) + rng.choice(GLUE) for _ in range(rng.randint(1, 8))
        )
        normal = normalise(text)
        tokens = find_numbers(text)

        ends = [0, *(token.end for token in tokens)]
        assert all(end <= token.start for end, token in zip(ends, tokens, strict=False)), text
        for token in tokens:
            assert token.text in normal[token.start : token.end], text
            assert abs(token.value) == Decimal(token.text.replace(",", "")), text

        inside = {at for token in tokens for at in range(token.start, token.end)}
        for run in re.finditer(r"\d[\d.,]*", normal):
            around = normal[max(run.start() - 1, 0) : run.start()] + normal[run.end() :][:1]
            if any(char.isalpha() or char == "\u2044" for char in around):
                continue
            digits = {at for at in range(*run.span()) if normal[at].isdigit()}
            assert digits <= inside, (text, run.group())
            covered += len(digits)
    assert covered > 1000


RAW_NUMBERS = (
    "$43.0\u00a0billion",
    "$43.0\u00b9 billion",
    "12%",
    "\uff11\uff12\uff05",
    "\u22125.2%",
    "($5.2\t\nmillion)",
    "1,2\u00ad34",
)
SEPARATORS = (
    " \ufb01rst ",
    "\t\u200bthen\u00ad\n",
    "\u00b9 cafe\u0301\u00a0\u00a0",
    "\u00a0\u2014 later\u2003\u200b",
    "; ",
)


def test_find_quote_maps_a_number_to_the_source_when_given_the_text_before_it():
    """The normalised text up to an offset occurs first at the start, so its span ends there."""
    for seed in SEEDS:
        rng = random.Random(seed)
        source = "\u200b\n Sales"
        expected: list[tuple[int, int]] = []
        for _ in range(rng.randint(1, 5)):
            source += rng.choice(SEPARATORS)
            raw = rng.choice(RAW_NUMBERS)
            expected.append((len(source), len(source) + len(raw)))
            source += raw
        source += rng.choice(SEPARATORS)
        normal = normalise(source)

        spans: list[tuple[int, int]] = []
        for token in find_numbers(source):
            first = find_quote(normal[: token.start + 1], source)
            whole = find_quote(normal[: token.end], source)
            assert first is not None
            assert whole is not None
            spans.append((first[1] - 1, whole[1]))

        assert spans == expected, ascii(source)


def make_token(value: str, scale: Scale = "one", flag: Flag = None, start: int = 0) -> NumberToken:
    digits = value.lstrip("-")
    return NumberToken(
        text=digits,
        value=Decimal(value),
        decimals=len(digits.partition(".")[2]),
        scale=scale,
        currency=flag == "currency",
        percent=flag == "percent",
        bps=flag == "bps",
        start=start,
        end=start + len(digits),
    )


@pytest.mark.parametrize(
    ("value_text", "value"),
    [
        ("43.0", "43.0"),
        ("43", "43.0"),
        ("43.0", "43"),
        ("5.2", "-5.2"),
        ("-5.2", "5.2"),
        ("\u22125.2", "-5.2"),
        ("(5.2)", "-5.2"),
        ("1,234.5", "1234.5"),
        ("\uff14\uff13", "43"),
    ],
    ids=ascii,
)
def test_returns_the_token_when_the_value_is_equal_without_its_sign(value_text: str, value: str):
    token = make_token(value)

    assert match_number(NumberClaim(value_text=value_text), [token]) == token


@pytest.mark.parametrize("value_text", ["43.04", "43.1", "42.9999999999", "3.0", "4.30", "430"])
def test_rejects_the_value_when_it_is_only_close(value_text: str):
    claim = NumberClaim(value_text=value_text)

    assert match_number(claim, [make_token("43.0")]) == "number_not_in_quote"


UNIT_FLAGS: dict[Unit, Flag] = {
    "USD": "currency",
    "USD/shares": "currency",
    "pct": "percent",
    "bps": "bps",
    "shares": None,
    "count": None,
    "ratio": None,
    "none": None,
}


@pytest.mark.parametrize("flag", [None, "currency", "percent", "bps"])
@pytest.mark.parametrize("unit", UNIT_FLAGS)
def test_accepts_the_token_only_when_its_flag_fits_the_unit(unit: Unit, flag: Flag):
    token = make_token("43.0", flag=flag)
    expected = token if UNIT_FLAGS[unit] == flag else "unit_mismatch"

    assert match_number(NumberClaim(value_text="43.0", unit=unit), [token]) == expected


def test_returns_the_first_full_match_when_several_tokens_have_the_value():
    tokens = [
        make_token("43.0", "million", "currency", start=0),
        make_token("43.0", "billion", start=10),
        make_token("43.0", "billion", "currency", start=20),
        make_token("43.0", "billion", "currency", start=30),
    ]

    match = match_number(NumberClaim(value_text="43.0", scale="billion", unit="USD"), tokens)

    assert match == tokens[2]


MILLION_DOLLARS = make_token("43.0", "million", "currency")
PLAIN_BILLION = make_token("43.0", "billion")
OTHER_VALUE = make_token("44.0", "billion", "currency")


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        pytest.param([], "number_not_in_quote", id="no-token"),
        pytest.param([OTHER_VALUE], "number_not_in_quote", id="value"),
        pytest.param([MILLION_DOLLARS], "scale_mismatch", id="scale"),
        pytest.param([OTHER_VALUE, MILLION_DOLLARS], "scale_mismatch", id="value-then-scale"),
        pytest.param([make_token("43.0")], "scale_mismatch", id="scale-and-unit"),
        pytest.param([PLAIN_BILLION], "unit_mismatch", id="unit"),
        pytest.param([MILLION_DOLLARS, PLAIN_BILLION], "unit_mismatch", id="scale-then-unit"),
        pytest.param([PLAIN_BILLION, MILLION_DOLLARS], "unit_mismatch", id="unit-then-scale"),
    ],
)
def test_names_the_first_rule_that_no_token_passes_when_nothing_matches(
    tokens: list[NumberToken], expected: QuoteReason
):
    claim = NumberClaim(value_text="43.0", scale="billion", unit="USD")

    assert match_number(claim, tokens) == expected


@pytest.mark.parametrize(
    "value_text",
    [
        *("", " ", "$43.0", "43.0%", "43.0 billion", "4-3", "43 43", "1e3", "1_000"),
        *("NaN", "sNaN", "Infinity", "-Infinity", "abc", ".", "-"),
    ],
)
def test_reports_no_number_when_the_claim_is_not_one_plain_number(value_text: str):
    tokens = [make_token("43.0"), make_token("1000"), make_token("0")]

    assert match_number(NumberClaim(value_text=value_text), tokens) == "number_not_in_quote"


@pytest.mark.parametrize(
    ("quote", "source", "matched"),
    [
        pytest.param(QUOTE, SOURCE, QUOTE, id="exact"),
        pytest.param(
            "first  quarter\tof\nfiscal 2026 was $43.0 billion", SOURCE, QUOTE, id="whitespace"
        ),
        pytest.param(
            QUOTE,
            SOURCE.replace("$43.0 ", "$43.0\u00a0"),
            QUOTE.replace("$43.0 ", "$43.0\u00a0"),
            id="no-break-space",
        ),
        pytest.param(
            "the company's plan - as stated",
            "See the company\u2019s plan \u2014 as stated.",
            "the company\u2019s plan \u2014 as stated",
            id="quote-mark-and-dash",
        ),
        pytest.param(
            QUOTE,
            SOURCE.replace("quarter", "quar\u00adt\u200ber"),
            QUOTE.replace("quarter", "quar\u00adt\u200ber"),
            id="invisible-characters",
        ),
        pytest.param(
            QUOTE,
            SOURCE.replace("first", "\ufb01rst"),
            QUOTE.replace("first", "\ufb01rst"),
            id="ligature",
        ),
        pytest.param(
            "sales at the cafe\u0301 chain grew",
            "The sales at the caf\u00e9 chain grew again.",
            "sales at the caf\u00e9 chain grew",
            id="decomposed-accent",
        ),
        pytest.param(QUOTE, f"{SOURCE} {SOURCE}", QUOTE, id="twice-in-the-source"),
    ],
)
def test_accepts_the_quote_with_its_first_span_when_the_source_holds_it(
    quote: str, source: str, matched: str
):
    result = check_quote(quote, source)

    start = source.index(matched)
    assert result.ok is True
    assert result.reason is None
    assert (result.start, result.end) == (start, start + len(matched))
    assert result.numbers == []


@pytest.mark.parametrize(
    ("quote", "reason"),
    [
        pytest.param(QUOTE.replace("43.0", "43.1"), "quote_not_found", id="other-number"),
        pytest.param(QUOTE.replace("fiscal", "Fiscal"), "quote_not_found", id="other-case"),
        pytest.param(f"{QUOTE}s", "quote_not_found", id="extra-letter"),
        pytest.param("Revenue ... was $43.0 billion", "quote_not_found", id="ellipsis"),
        pytest.param("was $43.0", "quote_too_short", id="short"),
    ],
)
def test_rejects_the_quote_without_a_span_when_the_source_check_fails(
    quote: str, reason: QuoteReason
):
    result = check_quote(quote, SOURCE)

    assert result.model_dump() == {
        "ok": False,
        "reason": reason,
        "start": None,
        "end": None,
        "numbers": [],
    }


@pytest.mark.parametrize(
    ("quote", "claim", "written"),
    [
        pytest.param(QUOTE, ("43.0", "billion", "USD"), "$43.0 billion", id="as-written"),
        pytest.param(QUOTE, ("43", "billion", "USD"), "$43.0 billion", id="without-decimals"),
        pytest.param(SOURCE, ("12", "one", "pct"), "12%", id="percent"),
        pytest.param(SOURCE, ("2026", "one", "none"), "2026", id="year"),
    ],
)
def test_returns_the_quote_token_when_the_claim_is_in_the_quote(
    quote: str, claim: tuple[str, Scale, Unit], written: str
):
    value_text, scale, unit = claim

    result = check_quote(
        quote, SOURCE, [NumberClaim(value_text=value_text, scale=scale, unit=unit)]
    )

    assert result.ok is True
    assert result.reason is None
    (token,) = result.numbers
    assert token.value == Decimal(value_text)
    assert normalise(quote)[token.start : token.end] == written


@pytest.mark.parametrize(
    ("claim", "reason"),
    [
        pytest.param(("43.04", "billion", "USD"), "number_not_in_quote", id="more-decimals"),
        pytest.param(("3.0", "billion", "USD"), "number_not_in_quote", id="part-of-the-number"),
        pytest.param(("43.0", "million", "USD"), "scale_mismatch", id="other-scale"),
        pytest.param(("43.0", "one", "USD"), "scale_mismatch", id="no-scale"),
        pytest.param(("43.0", "billion", "pct"), "unit_mismatch", id="other-unit"),
        pytest.param(("12", "one", "pct"), "number_not_in_quote", id="outside-the-quote"),
    ],
)
def test_keeps_the_span_and_no_numbers_when_a_claim_fails(
    claim: tuple[str, Scale, Unit], reason: QuoteReason
):
    value_text, scale, unit = claim

    result = check_quote(
        QUOTE, SOURCE, [NumberClaim(value_text=value_text, scale=scale, unit=unit)]
    )

    start = SOURCE.index(QUOTE)
    assert result.model_dump() == {
        "ok": False,
        "reason": reason,
        "start": start,
        "end": start + len(QUOTE),
        "numbers": [],
    }


REVENUE = NumberClaim(value_text="43.0", scale="billion", unit="USD")
GROWTH = NumberClaim(value_text="12", unit="pct")
WRONG_SCALE = NumberClaim(value_text="43.0", scale="million", unit="USD")
ABSENT = NumberClaim(value_text="99")


def test_returns_tokens_in_claim_order_when_claims_are_not_in_text_order():
    result = check_quote(SOURCE, SOURCE, [GROWTH, REVENUE, GROWTH])

    assert result.ok is True
    assert [token.text for token in result.numbers] == ["12", "43.0", "12"]


@pytest.mark.parametrize(
    ("claims", "reason"),
    [
        pytest.param([WRONG_SCALE, ABSENT], "scale_mismatch", id="scale-first"),
        pytest.param([ABSENT, WRONG_SCALE], "number_not_in_quote", id="value-first"),
        pytest.param([REVENUE, WRONG_SCALE], "scale_mismatch", id="good-claim-first"),
    ],
)
def test_reports_the_first_failed_claim_when_several_are_given(
    claims: list[NumberClaim], reason: QuoteReason
):
    result = check_quote(SOURCE, SOURCE, claims)

    assert (result.ok, result.reason, result.numbers) == (False, reason, [])


@pytest.mark.parametrize(
    ("quote", "reason"),
    [
        pytest.param("not there", "quote_too_short", id="short-and-absent"),
        pytest.param("this text is not in the source", "quote_not_found", id="absent"),
    ],
)
def test_reports_the_quote_failure_first_when_a_claim_also_fails(quote: str, reason: QuoteReason):
    assert check_quote(quote, SOURCE, [ABSENT]).reason == reason


@pytest.mark.parametrize(
    ("quote", "min_chars", "reason"),
    [
        pytest.param("quarter of fiscal 20", 20, None, id="equal"),
        pytest.param("quarter of fiscal 2", 20, "quote_too_short", id="one-less"),
        pytest.param("  quarter  of fiscal 2 ", 20, "quote_too_short", id="raw-is-longer"),
        pytest.param("\ufb01rst quarter of fisc", 21, None, id="raw-is-shorter"),
        pytest.param("was $43.0", 9, None, id="lower-limit-equal"),
        pytest.param("was $43.0", 10, "quote_too_short", id="lower-limit-one-less"),
        pytest.param("", 0, "quote_not_found", id="empty-without-a-limit"),
    ],
)
def test_compares_the_normalised_length_when_checking_min_chars(
    quote: str, min_chars: int, reason: QuoteReason | None
):
    assert check_quote(quote, SOURCE, min_chars=min_chars).reason == reason


def test_requires_twenty_characters_when_min_chars_is_not_given():
    assert check_quote("quarter of fiscal 20", SOURCE).ok is True
    assert check_quote("quarter of fiscal 2", SOURCE).reason == "quote_too_short"


LOSS = "The operating margin changed by -5.2% in the last quarter of the year."


@pytest.mark.parametrize(
    ("quote", "source", "claim"),
    [
        pytest.param(
            "3.0 billion, up 12% from a year ago",
            SOURCE,
            NumberClaim(value_text="3.0", scale="billion"),
            id="first-digit",
        ),
        pytest.param(
            "43.0 billion, up 12% from a year ago",
            SOURCE,
            NumberClaim(value_text="43.0", scale="billion"),
            id="dollar-sign",
        ),
        pytest.param(
            "quarter of fiscal 2026 was $43",
            SOURCE,
            NumberClaim(value_text="43", unit="USD"),
            id="decimals",
        ),
        pytest.param(
            "quarter of fiscal 2026 was $43.0",
            SOURCE,
            NumberClaim(value_text="43.0", unit="USD"),
            id="scale",
        ),
        pytest.param(
            "2026 was $43.0 billion, up 12", SOURCE, NumberClaim(value_text="12"), id="percent"
        ),
        pytest.param(
            "5.2% in the last quarter", LOSS, NumberClaim(value_text="5.2", unit="pct"), id="sign"
        ),
    ],
)
def test_rejects_the_number_when_the_quote_cuts_it(quote: str, source: str, claim: NumberClaim):
    result = check_quote(quote, source, [claim])

    start = source.index(quote)
    assert (result.ok, result.reason) == (False, "number_not_in_quote")
    assert (result.start, result.end) == (start, start + len(quote))


def test_accepts_a_whole_number_when_the_quote_cuts_another_one():
    result = check_quote("3.0 billion, up 12% from a year ago", SOURCE, [GROWTH])

    assert result.ok is True
    assert [token.text for token in result.numbers] == ["12"]


def test_accepts_the_numbers_when_the_source_has_other_characters_before_them():
    source = (
        "\u200b\n\n The \ufb01rst\u00a0\u00a0note\u00b9 \u2014 for fiscal\t 2025.\r\n"
        "Revenue for  the \ufb01rst quar\u00adter of fiscal 2026 was $43.0\u00b9\u00a0billion, "
        "up 12% from a year ago."
    )

    result = check_quote(SOURCE, source, [REVENUE, GROWTH])

    assert result.ok is True
    assert (result.start, result.end) == (source.index("Revenue"), len(source))
    assert [token.text for token in result.numbers] == ["43.0", "12"]


def test_checks_quote_and_numbers_within_a_second_when_the_source_is_one_megabyte():
    line = "Revenue for the \ufb01rst quarter of  fiscal 2025 was $39.5\u00a0billion, up 9.5%.\n"
    source = line * (1_000_000 // len(line) + 1) + SOURCE
    assert len(source) > 1_000_000

    started = time.perf_counter()
    result = check_quote(QUOTE, source, [REVENUE])
    elapsed = time.perf_counter() - started

    assert result.ok is True
    assert (result.start, result.end) == (source.rindex(QUOTE), source.rindex(QUOTE) + len(QUOTE))
    assert elapsed < 1


@pytest.mark.parametrize(
    ("term", "text", "expected"),
    [
        ("Intel", "Intel", True),
        ("Intel", "INTEL's plan", True),
        ("Intel", "an Intel-based server", True),
        ("Intel", "market intelligence", False),
        ("Intel", "Mintel data", False),
        ("Intel", "the Intel7 node", False),
        ("Intel", "intelligence at Intel", True),
        ("intel", "at INTEL.", True),
        ("C3.ai Inc.", "bought C3.ai Inc. in May", True),
        ("C3.ai Inc.", "bought C3.ai Inc.", True),
        ("C3.ai", "the C3xai name", False),
        ("McDonald's", "at McDonald\u2019s today", True),
        ("Micron\u00a0Technology", "from Micron \n Technology", True),
        ("Intel", "from In\u00adtel", True),
        ("", "Intel", False),
        ("", "", False),
        (" \u200b", "Intel and others", False),
    ],
    ids=ascii,
)
def test_finds_the_term_only_when_it_is_a_whole_word(term: str, text: str, expected: bool):
    assert contains_term(term, text) is expected
