import random
import re
import sys
import time
import unicodedata
from decimal import Decimal

import pytest

from thesischeck.quotes import (
    NumberClaim,
    Scale,
    Unit,
    check_quote,
    find_numbers,
    find_quote,
    normalise,
)

CHARS = [
    char
    for char in map(chr, range(sys.maxunicode + 1))
    if unicodedata.category(char) not in ("Cn", "Co", "Cs")
]
FORMAT_CHARS = [char for char in CHARS if unicodedata.category(char) == "Cf"]


def is_accepted(
    quote: str, value_text: str, scale: Scale = "one", unit: Unit = "none", source: str = ""
) -> bool:
    claim = NumberClaim(value_text=value_text, scale=scale, unit=unit)
    result = check_quote(quote, source or quote, [claim])
    assert result.reason not in ("quote_too_short", "quote_not_found")
    return result.ok


SCALE_WORDS = (
    *("thousand", "million", "billion", "trillion", "Billion", "BILLION", "millions", "hundred"),
    *("K", "k", "M", "m", "MM", "mm", "Mn", "mln", "mil", "B", "b", "Bn", "BN", "bn", "bln"),
    *("T", "tn", "TN", "trn"),
)
PERCENT_WORDS = (
    *("%", "percent", "Percent", "PERCENT", "per cent", "pct", "Pct.", "percentage points"),
    *("Percentage Points", "percentage-point", "pp", "bps", "BPS", "bp", "basis points"),
    *("Basis Points", "basis-point"),
)
JOINTS = (
    *("", " ", "-", " - ", "\u2013", "\u00a0", "(1) ", "(1)", " (1) ", "(a) ", "[2] ", "(1)(2) "),
    *("(1, 2) ", "* ", "*", "** ", "\u2020 ", "\u00b9 ", "\u2460 ", "\u2081 ", "+ ", "_", " ("),
)


@pytest.mark.parametrize("joint", JOINTS, ids=ascii)
@pytest.mark.parametrize("word", SCALE_WORDS + PERCENT_WORDS)
def test_rejects_a_plain_claim_when_a_scale_or_percent_word_follows_the_number(
    word: str, joint: str
):
    quote = f"The number for the quarter was 43.0{joint}{word}, up from last year."

    assert not is_accepted(quote, "43.0")


@pytest.mark.parametrize("joint", JOINTS, ids=ascii)
@pytest.mark.parametrize("word", SCALE_WORDS)
def test_rejects_a_plain_dollar_claim_when_a_scale_word_follows_the_number(word: str, joint: str):
    quote = f"Revenue for the quarter was $43.0{joint}{word}, up from last year."

    assert not is_accepted(quote, "43.0", unit="USD")


@pytest.mark.parametrize("word", ["Bn", "B", "Percent", "- billion", "(1) billion"])
@pytest.mark.parametrize("joint", [" to ", "-", " - "])
def test_rejects_the_first_number_of_a_range_when_the_word_of_the_second_is_not_read(
    joint: str, word: str
):
    quote = f"The number for the quarter was 43{joint}45 {word}, up from last year."

    assert not is_accepted(quote, "43")
    assert not is_accepted(quote, "45")


def test_rejects_a_footnote_mark_as_a_number_when_a_scale_word_follows_it():
    quote = "Revenue for the quarter was $43.0(1) billion, up from last year."

    assert not is_accepted(quote, "1", "billion")


def test_rejects_the_number_when_the_quote_ends_before_a_word_that_is_not_read():
    source = "Revenue for the quarter was $43.0 Bn, up from last year."

    assert not is_accepted("Revenue for the quarter was $43.0", "43.0", unit="USD", source=source)


@pytest.mark.parametrize(
    "rest",
    ["millionaires", "M&A deals", "new stores", "[1]", "; Percent of sales"],
)
def test_accepts_a_plain_claim_when_no_scale_or_percent_word_follows(rest: str):
    assert is_accepted(f"The number for the quarter was 43 {rest}", "43")


def test_rejects_a_plain_claim_when_a_scale_note_follows():
    assert not is_accepted("The number for the quarter was 43 (in millions)", "43")


@pytest.mark.parametrize(
    ("text", "scale", "percent"),
    [
        ("43.0-billion", "billion", False),
        ("43.0-Million", "million", False),
        ("43.0-percent", "one", True),
    ],
)
def test_reads_the_word_when_a_hyphen_joins_it_to_the_number(
    text: str, scale: Scale, percent: bool
):
    (token,) = find_numbers(f"a {text} rise")

    assert (token.value, token.scale, token.percent) == (Decimal("43.0"), scale, percent)
    assert normalise(f"a {text} rise")[token.start : token.end] == text


def test_reads_a_range_when_a_hyphen_joins_two_numbers():
    tokens = find_numbers("about 10-12 million there")

    assert [(token.value, token.scale) for token in tokens] == [(10, "million"), (12, "million")]


def test_never_changes_the_value_when_any_character_follows_the_number():
    text = " ; ".join(
        f"$43.0{char} billion" for char in CHARS if unicodedata.category(char) != "Nd"
    )

    assert {token.text for token in find_numbers(text) if token.value != Decimal("43.0")} == set()


@pytest.mark.parametrize("char", "\u2081\u2460\u2469\u2474\u2488\U0001f100\U0001f10a", ids=ascii)
def test_reads_the_scale_when_a_footnote_digit_follows_the_number(char: str):
    (token,) = find_numbers(f"$43.0{char} billion")

    assert (token.text, token.scale) == ("43.0", "billion")


def test_deletes_every_format_character():
    assert [ascii(char) for char in FORMAT_CHARS if normalise(f"4{char}3.0") != "43.0"] == []


def test_deletes_only_format_characters_and_footnote_digits():
    footnotes = {
        char
        for char in CHARS
        if unicodedata.category(char) == "No"
        and re.fullmatch(r"[\d().,]+", unicodedata.normalize("NFKC", char))
    }

    deleted = {char for char in CHARS if normalise(f"a{char}b") == "ab"}

    assert {ascii(char) for char in deleted ^ footnotes ^ set(FORMAT_CHARS)} == set()


@pytest.mark.parametrize("char", ["\u2060", "\u200e", "\u2063"], ids=ascii)
def test_rejects_part_of_a_number_when_a_format_character_splits_it(char: str):
    source = f"Revenue for the quarter was 4{char}3.0 billion, up from last year."

    assert not is_accepted("3.0 billion, up from last year", "3.0", "billion", source=source)


def test_changes_nothing_more_when_random_text_with_any_character_is_normalised_twice():
    rng = random.Random(3)
    for _ in range(20_000):
        text = "".join(rng.choices(CHARS, k=3) + rng.choices(FORMAT_CHARS, k=2) + ["1", "\u0301"])
        shuffled = "".join(rng.sample(text, len(text)))
        once = normalise(shuffled)
        assert normalise(once) == once, ascii(shuffled)


@pytest.mark.parametrize("space", [" ", "\u00a0", "\u2009", "\u202f"], ids=ascii)
@pytest.mark.parametrize(
    ("digits", "parts"),
    [
        ("1 234", ["1", "234"]),
        ("12 345 678", ["12", "345", "678"]),
        ("1 234.5", ["1", "234.5"]),
        ("1 234,5", ["1", "234", "5"]),
    ],
)
def test_reads_but_never_verifies_a_part_when_spaces_separate_the_thousands(
    digits: str, parts: list[str], space: str
):
    quote = f"Backlog was ${digits.replace(' ', space)} million there"

    tokens = find_numbers(quote)

    assert [token.text for token in tokens] == parts
    for token in tokens:
        unit: Unit = "USD" if token.currency else "none"
        assert not is_accepted(quote, token.text, token.scale, unit)


def test_rejects_the_last_group_when_the_quote_cuts_a_number_with_spaces():
    source = "Backlog is $1 234 million at the end of the year."

    assert not is_accepted("234 million at the end", "234", "million", source=source)


def test_rejects_the_first_number_of_a_range_when_the_second_has_spaces():
    quote = "Backlog went from $900 to $1 234 million there"

    assert not is_accepted(quote, "900", unit="USD")


@pytest.mark.parametrize(
    ("quote", "value_text", "scale"),
    [
        ("Backlog of store 43.0 234 million", "234", "million"),
        ("Stores in Q3 500 of them new", "500", "one"),
        ("Stores in 2026 500 of them new", "500", "one"),
    ],
)
def test_accepts_three_digits_when_no_group_can_stand_before_them(
    quote: str, value_text: str, scale: Scale
):
    assert is_accepted(quote, value_text, scale)


def test_covers_every_digit_when_numbers_have_three_digits():
    rng = random.Random(7)
    pieces = ("7", "43", "234", "500", "2026", "1,234", "43.0")
    glue = (" ", "-", " - ", "; ", " $", "% ", " to ", " and ", " million ", "-seat ", "x ")
    for _ in range(3000):
        text = "".join(rng.choice(pieces) + rng.choice(glue) for _ in range(rng.randint(1, 8)))
        normal = normalise(text)
        inside = {at for token in find_numbers(text) for at in range(token.start, token.end)}
        assert {at for at, char in enumerate(normal) if char.isdigit()} <= inside, text


def test_reads_both_numbers_when_the_second_is_not_a_group_of_three():
    assert [t.text for t in find_numbers("in Q3 500 of 12 2026 and 7 43")] == [
        *("500", "12", "2026", "7", "43"),
    ]


@pytest.mark.parametrize(
    ("text", "value"),
    [("7 1/2%", "7.5"), ("7-1/2%", "7.5"), ("5 3/8%", "5.375"), ("1,234 1/4%", "1234.25")],
)
def test_reads_one_number_when_an_ascii_fraction_follows_a_whole_number(text: str, value: str):
    (token,) = find_numbers(f"the {text} notes")

    assert (token.value, token.percent) == (Decimal(value), True)
    assert f"the {text} notes"[token.start : token.end] == text


def test_rejects_the_denominator_when_the_quote_cuts_a_mixed_fraction():
    source = "The company sold 7 1/2% Senior Notes due 2030 in May."

    assert not is_accepted("2% Senior Notes due 2030", "2", unit="pct", source=source)


@pytest.mark.parametrize("text", ["12/27/2026", "5 12/27/2026", "5 12/8/2026", "24 7/365"])
def test_reads_separate_numbers_when_a_slash_is_not_a_fraction(text: str):
    assert [token.text for token in find_numbers(text)] == text.replace("/", " ").split()


@pytest.mark.parametrize(
    ("quote", "source", "value_text"),
    [
        pytest.param(
            "Margins rose 10", "Margins rose 10 to 12 percentage points", "10", id="words-after"
        ),
        pytest.param(
            "3 for the new plant",
            "It will pay between $2 1/2 billion dollars and 3 for the new plant",
            "3",
            id="six-words-before",
        ),
    ],
)
def test_rejects_the_number_when_its_unit_is_outside_the_quote(
    quote: str, source: str, value_text: str
):
    result = check_quote(quote, source, [NumberClaim(value_text=value_text)], min_chars=5)

    assert (result.ok, result.reason) == (False, "number_not_in_quote")


@pytest.mark.parametrize("text", ["Q43.04", "v1.2 million"])
def test_gives_no_number_when_a_letter_precedes_a_decimal(text: str):
    assert find_numbers(f"the {text} case") == []


def test_reads_a_whole_number_when_a_letter_precedes_the_point():
    (token,) = find_numbers("the x.5 case")

    assert (token.text, token.value) == ("5", 5)


def test_finds_the_quote_when_it_ends_after_a_spacing_mark_on_a_digit():
    source = "it was 5\u00a8 up"

    assert find_quote("was 5\u00a8", source) == (3, 9)


def test_rejects_the_number_when_a_footnote_mark_and_a_dollar_sign_precede_it():
    quote = "The number was (1)$51,234 % of the total"

    assert not is_accepted(quote, "51,234", unit="USD")


def test_finds_the_quote_in_time_when_a_letter_has_twenty_thousand_marks():
    word = "a" + "\u0301" * 20_000
    source = f"was {word}b up"

    started = time.perf_counter()
    span = find_quote("b up", source)
    elapsed = time.perf_counter() - started

    assert span == (len(source) - 4, len(source))
    assert elapsed < 1


def test_checks_the_numbers_in_time_when_a_number_has_thousands_of_footnote_marks():
    quote = "The number was 43.0" + "(1)" * 8000

    started = time.perf_counter()
    accepted = is_accepted(quote, "43.0")
    elapsed = time.perf_counter() - started

    assert accepted
    assert elapsed < 2


@pytest.mark.parametrize("note", ["(b)", "(m)", "401(k)"])
def test_accepts_a_bare_number_when_the_source_holds_a_lone_letter_in_brackets(note: str):
    quote = "The company had 52 stores at year end"

    assert is_accepted(quote, "52", source=f"See {note} for the plans. {quote}.")


@pytest.mark.parametrize(
    ("text", "value_text", "scale", "unit"),
    [
        ("$1.2, 1.3 and 1.5 billion", "1.5", "billion", "none"),
        ("1.2 million and 1.5 million dollars", "1.2", "million", "none"),
        ("43.0 million (EUR)", "43.0", "million", "none"),
        ("43.0 cents", "43.0", "one", "none"),
        ("43.0 per 1,000 people", "43.0", "one", "none"),
        ("43.0 million of dollars", "43.0", "million", "none"),
        ("$43.0 million and $45.0 million CAD", "43.0", "million", "USD"),
        ("$5 (or $6 million), up from $4", "5", "one", "USD"),
        ("43 as much as 45 billion", "43", "one", "none"),
    ],
)
def test_rejects_the_number_when_the_text_after_it_changes_its_unit(
    text: str, value_text: str, scale: Scale, unit: Unit
):
    assert not is_accepted(f"The number for the quarter was {text}", value_text, scale, unit)


@pytest.mark.parametrize("digits", ["1 ,234", "1 , 234"])
def test_rejects_the_last_group_when_a_space_precedes_the_comma(digits: str):
    assert not is_accepted(f"The number for the quarter was {digits} million", "234", "million")


@pytest.mark.parametrize(
    ("text", "value_text"), [("$43.0 million [1] there", "1"), ("$43.0 (1, 2) billion", "2")]
)
def test_rejects_a_footnote_mark_as_a_number_when_it_follows_an_amount(text: str, value_text: str):
    assert not is_accepted(f"The number for the quarter was {text}", value_text)


@pytest.mark.parametrize(
    ("text", "value_text", "scale", "unit"),
    [
        ("pays $5 per thousand units", "5", "one", "USD"),
        ("won $6 million last year", "6", "million", "USD"),
        ("won 5 contracts last year", "5", "one", "none"),
    ],
)
def test_accepts_the_number_when_a_scale_or_currency_word_belongs_to_the_sentence(
    text: str, value_text: str, scale: Scale, unit: Unit
):
    assert is_accepted(f"The company {text}", value_text, scale, unit)


def test_rejects_a_plain_claim_when_any_currency_symbol_precedes_the_number():
    symbols = {
        symbol
        for char in CHARS
        if unicodedata.category(char) == "Sc"
        for symbol in normalise(char)
        if unicodedata.category(symbol) == "Sc"
    }

    accepted = [
        ascii(symbol)
        for symbol in symbols
        if is_accepted(f"The number was {symbol}43.0 million", "43.0", "million")
    ]

    assert len(symbols) > 50
    assert accepted == []


def test_equals_plain_nfkc_when_a_letter_has_many_random_marks():
    rng = random.Random(11)
    marks = [char for char in CHARS if unicodedata.combining(char)]
    for _ in range(1000):
        text = "a" + "".join(rng.choices(marks, k=rng.randint(30, 60))) + "b"
        assert normalise(text) == unicodedata.normalize("NFKC", text), ascii(text)


@pytest.mark.parametrize("prefix", ["", "a", "ab"])
def test_maps_the_span_when_a_long_word_has_decomposed_hangul_syllables(prefix: str):
    filler, wanted = (unicodedata.normalize("NFD", char) for char in "\ud55c\uae00")
    for before in range(300, 1200, 7):
        start = len(prefix) + before * len(filler)
        source = prefix + filler * before + wanted + filler * (1200 - before)
        assert find_quote(wanted, source) == (start, start + len(wanted)), before


def test_finds_no_quote_in_time_when_a_long_word_rejects_many_matches():
    source = "\ufb01a" * 20_000

    started = time.perf_counter()
    span = find_quote("ia", source)
    elapsed = time.perf_counter() - started

    assert span is None
    assert elapsed < 1


def test_finds_no_quote_when_it_cuts_a_mark_that_has_no_composed_form():
    source = "it was x\u0301 up"

    assert find_quote("was x", source) is None
    assert find_quote("was x\u0301", source) == (3, 9)


@pytest.mark.parametrize(
    ("quote", "value_text", "scale", "unit"),
    [
        ("Orders for the year were $5-7M", "5", "million", "USD"),
        ("Orders for the year were $5-7M", "7", "million", "USD"),
        ("It pays the greater of $250,000 or $1 million", "250,000", "one", "USD"),
        ("The price fell from $45 to $43 billion", "45", "one", "USD"),
        ("Backlog was, in 2026, $45 billion", "2026", "one", "none"),
        ("Revenue was 43.0 million U.S. dollars", "43.0", "million", "USD"),
        ("The mine sold 5 million pounds of copper", "5", "million", "none"),
        ("It expects $72 to 73 billion of revenue", "72", "billion", "USD"),
        ("It expects $72 to 73 billion of revenue", "73", "billion", "USD"),
        ("The company has ALL 5 stores open", "5", "one", "none"),
    ],
)
def test_known_gap_rejects_a_right_claim(quote: str, value_text: str, scale: Scale, unit: Unit):
    assert not is_accepted(quote, value_text, scale, unit)


@pytest.mark.parametrize(
    ("quote", "value_text", "unit", "sentence"),
    [
        ("The company has 52 stores open", "52", "none", "It cost millions of dollars."),
        ("It earned 1.25 per share in the year", "1.25", "none", "Table (in millions)."),
    ],
)
def test_known_gap_rejects_a_right_bare_number_when_another_sentence_names_a_scale(
    quote: str, value_text: str, unit: Unit, sentence: str
):
    assert not is_accepted(quote, value_text, unit=unit, source=f"{sentence} {quote}.")


@pytest.mark.parametrize(
    ("quote", "value_text", "scale", "unit"),
    [
        ("Orders were 43.0 as against 45.0 billion", "43.0", "one", "none"),
        ("Orders rose on day 5 to 7 million", "5", "million", "none"),
        ("The count was about 5 x 10 6 cells", "6", "one", "none"),
        ("Orders were 43.0 million-plus dollars", "43.0", "million", "none"),
        ("It paid CAD $5 million and $6 million", "6", "million", "USD"),
        ("The gap was 5 thousandths of an inch", "5", "one", "none"),
    ],
)
def test_known_gap_accepts_a_wrong_claim(quote: str, value_text: str, scale: Scale, unit: Unit):
    assert is_accepted(quote, value_text, scale, unit)


def test_known_gap_accepts_a_plain_claim_when_the_dollar_sign_is_far_before_the_quote():
    quote = "7 billion in the year there"

    assert not is_accepted(quote, "7", "billion", source=f"It paid $5{', 7' * 20}, {quote}")
    assert is_accepted(quote, "7", "billion", source=f"It paid $5{', 7' * 200}, {quote}")


def test_known_gap_accepts_a_bare_number_when_the_scale_note_is_in_another_passage():
    passage = "Revenue for the quarter was 391 there."

    assert not is_accepted(passage, "391", source=f"(in millions) {passage}")
    assert is_accepted(passage, "391", source=passage)
