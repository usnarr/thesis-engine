import random
import time
from collections.abc import Callable
from decimal import Decimal
from itertools import product
from typing import get_args

import pytest

from thesischeck.quotes import (
    NumberClaim,
    NumberToken,
    Scale,
    Unit,
    check_quote,
    find_numbers,
    find_quote,
    match_number,
    normalise,
)

Reading = tuple[Scale, Unit]

SCALES: tuple[Scale, ...] = get_args(Scale)
UNITS: tuple[Unit, ...] = get_args(Unit)
DOLLAR_UNITS: tuple[Unit, ...] = ("USD", "USD/shares")
PLAIN_UNITS: tuple[Unit, ...] = ("shares", "count", "ratio", "none")
SAME_FIT: dict[Unit, tuple[Unit, ...]] = {
    "USD": DOLLAR_UNITS,
    "pct": ("pct",),
    "bps": ("bps",),
    "none": PLAIN_UNITS,
}


def read_all(quote: str, value: str, source: str) -> set[Reading]:
    """Return each scale and unit with which `value` verifies."""
    readings: set[Reading] = set()
    for scale, unit in product(SCALES, UNITS):
        claim = NumberClaim(value_text=value, scale=scale, unit=unit)
        result = check_quote(quote, source, [claim], min_chars=1)
        assert result.reason not in ("quote_too_short", "quote_not_found"), ascii(quote)
        if result.ok:
            readings.add((scale, unit))
    return readings


def place(text: str) -> list[tuple[str, str]]:
    """Return pairs of a quote and a source, with the text at each position."""
    return [
        (text, text),
        (text, f"The filing says {text} as shown."),
        (f"The filing says {text}", f"The filing says {text}"),
        (f"{text} as shown.", f"Sales rose. {text} as shown."),
        (text, f"The filing says {text.replace(' ', chr(0xA0))} as shown."),
    ]


def check_refused(text: str, *values: str) -> None:
    for (quote, source), value in product(place(text), values):
        assert read_all(quote, value, source) == set(), (ascii(quote), ascii(source), value)


def check_accepted(text: str, value: str, scale: Scale = "one", unit: Unit = "none") -> None:
    """Require the reading, and no reading with another scale or another kind of unit."""
    allowed = {(scale, fit) for fit in SAME_FIT[unit]}
    for quote, source in place(text):
        readings = read_all(quote, value, source)
        assert (scale, unit) in readings, (ascii(quote), ascii(source), value)
        assert readings <= allowed, (ascii(quote), ascii(source), value)


def check_never(text: str, value: str, wrong: set[Reading]) -> None:
    for quote, source in place(text):
        assert read_all(quote, value, source) & wrong == set(), (ascii(quote), ascii(source))


SCALE_ONE: set[Reading] = {("one", unit) for unit in UNITS}
ANY_SCALE: set[Reading] = {(s, unit) for s in SCALES if s != "one" for unit in UNITS}
ANY_DOLLAR: set[Reading] = {(scale, unit) for scale in SCALES for unit in DOLLAR_UNITS}
ANY_RATE: set[Reading] = {(scale, unit) for scale in SCALES for unit in ("pct", "bps")}
ANY_PLAIN: set[Reading] = {(scale, unit) for scale in SCALES for unit in PLAIN_UNITS}


def get_flags(token: NumberToken) -> set[str]:
    return {name for name in ("currency", "percent", "bps") if getattr(token, name)}


@pytest.mark.parametrize(
    ("text", "digits"),
    [
        *(("300 mm", "300"), ("300mm", "300"), ("2.5 mm", "2.5"), ("2.5mm", "2.5")),
        *(("5 tn", "5"), ("5tn", "5"), ("401K", "401"), ("3M", "3"), ("5B", "5")),
    ],
)
def test_reads_only_the_digits_when_a_short_scale_has_no_currency(text: str, digits: str):
    full = f"the {text} type"

    (token,) = find_numbers(full)

    assert (token.text, token.scale, get_flags(token)) == (digits, "one", set())
    assert full[token.start : token.end] == digits


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("300 mm wafers", ["300"]),
        ("300mm wafers", ["300"]),
        ("a 2.5 mm gap", ["2.5"]),
        ("5 to 7 mm", ["5", "7"]),
        ("5-7mm", ["5", "7"]),
        ("a $5 to 7 mm gap", ["5", "7"]),
        ("The 3M Company reported", ["3"]),
        ("The 401K plan", ["401"]),
        ("the 5B model", ["5"]),
        ("5 tn of steel", ["5"]),
        ("5tn of steel", ["5"]),
        ("5 to 7 tn of steel", ["5", "7"]),
    ],
)
def test_refuses_the_number_when_a_short_scale_has_no_currency(text: str, values: list[str]):
    check_refused(text, *values)


@pytest.mark.parametrize(
    ("text", "value", "scale"),
    [
        ("$300 mm", "300", "million"),
        ("$300mm", "300", "million"),
        ("300 mm dollars", "300", "million"),
        ("300 mm USD", "300", "million"),
        ("300mm dollars", "300", "million"),
        ("US$2.5 mm", "2.5", "million"),
        ("$3M", "3", "million"),
        ("3M dollars", "3", "million"),
        ("3M USD", "3", "million"),
        ("$401K", "401", "thousand"),
        ("401K dollars", "401", "thousand"),
        ("$5B", "5", "billion"),
        ("5B USD", "5", "billion"),
        ("$5 tn", "5", "trillion"),
        ("$5tn", "5", "trillion"),
        ("5 tn dollars", "5", "trillion"),
        ("5 tn USD", "5", "trillion"),
    ],
)
def test_accepts_the_scale_when_a_short_scale_has_a_dollar_unit(
    text: str, value: str, scale: Scale
):
    (token,) = find_numbers(text)

    assert (token.scale, get_flags(token)) == (scale, {"currency"})
    check_accepted(text, value, scale, "USD")


@pytest.mark.parametrize(
    ("text", "value", "scale"),
    [
        ("300 wafers", "300", "one"),
        ("5 million wafers", "5", "million"),
        ("5 trillion parameters", "5", "trillion"),
        ("5 bn devices", "5", "billion"),
    ],
)
def test_accepts_a_count_when_it_has_no_scale_or_a_full_scale(text: str, value: str, scale: Scale):
    check_accepted(text, value, scale)


@pytest.mark.parametrize(
    ("text", "refused", "last", "scale", "unit"),
    [
        ("$1.2, $1.3 and $1.5 billion", ["1.2", "1.3"], "1.5", "billion", "USD"),
        ("$1.2, $1.3, and $1.5 billion", ["1.2", "1.3"], "1.5", "billion", "USD"),
        ("$1.20, $1.18 and $1.5 trillion", ["1.20", "1.18"], "1.5", "trillion", "USD"),
        ("$5 or $6 million", ["5"], "6", "million", "USD"),
        ("$5 (or $6 million)", ["5"], "6", "million", "USD"),
        ("$5, down from $6 million", ["5"], "6", "million", "USD"),
        ("$5, up from $4 million", ["5"], "4", "million", "USD"),
        ("$5 and $6 million", ["5"], "6", "million", "USD"),
        ("$5 compared with $6 million", ["5"], "6", "million", "USD"),
        ("$5 versus $6 million", ["5"], "6", "million", "USD"),
        ("$5 and about $6 million", ["5"], "6", "million", "USD"),
        ("rose 5, 6 and 7 percent", ["5", "6"], "7", "one", "pct"),
        ("rose 5, 6 and 7%", ["5", "6"], "7", "one", "pct"),
        ("rose 5, 6, and 7 basis points", ["5", "6"], "7", "one", "bps"),
        ("rose 5, 6 and 7 bps", ["5", "6"], "7", "one", "bps"),
        ("paid 5, 6 and 7 dollars", ["5", "6"], "7", "one", "USD"),
        ("sold 5, 6 and 7 million units", ["5", "6"], "7", "million", "none"),
    ],
)
def test_accepts_only_the_last_number_when_a_list_shows_its_unit_once(
    text: str, refused: list[str], last: str, scale: Scale, unit: Unit
):
    check_refused(text, *refused)
    check_accepted(text, last, scale, unit)


@pytest.mark.parametrize(
    ("text", "value", "scale", "unit"),
    [
        ("$1.20 per share and $1.5 billion", "1.20", "one", "USD"),
        ("$1.20 per share and $1.5 billion", "1.5", "billion", "USD"),
        ("3, 5 and 7 stores for $6 million", "3", "one", "none"),
        ("3, 5 and 7 stores for $6 million", "5", "one", "none"),
        ("3, 5 and 7 stores for $6 million", "7", "one", "none"),
        ("3, 5 and 7 stores for $6 million", "6", "million", "USD"),
        ("85, 102 and 118", "85", "one", "none"),
        ("85, 102 and 118", "102", "one", "none"),
        ("85, 102 and 118", "118", "one", "none"),
        ("$1.2 billion, $1.3 billion and $1.5 billion", "1.2", "billion", "USD"),
        ("$1.2 billion, $1.3 billion and $1.5 billion", "1.3", "billion", "USD"),
        ("rose 5%, 6% and 7%", "5", "one", "pct"),
        ("$500 million and 3 new stores", "3", "one", "none"),
        ("in fiscal 2026, 234 million units", "234", "million", "none"),
    ],
)
def test_accepts_the_number_when_it_does_not_share_the_unit_of_the_next(
    text: str, value: str, scale: Scale, unit: Unit
):
    check_accepted(text, value, scale, unit)


@pytest.mark.parametrize("space", [" ", "\u00a0", "\u2009"], ids=ascii)
def test_refuses_each_number_when_only_spaces_separate_groups_of_three(space: str):
    check_refused(f"85{space}102{space}118", "85", "102", "118", "85102118")


@pytest.mark.parametrize("size", [2, 5, 7, 8, 9, 10, 20, 60])
def test_refuses_the_first_number_when_the_unit_ends_a_list_of_any_length(size: int):
    items = [f"${1 + at / 100:.2f}" for at in range(size)]
    source = f"We had sales of {', '.join(items[:-1])} and {items[-1]} billion"

    assert read_all("We had sales of $1.00", "1.00", source) == set()
    assert read_all(source, "1.00", source) == set()


@pytest.mark.parametrize("size", [1, 2, 4])
def test_accepts_the_first_number_when_the_source_ends_with_a_list_without_a_unit(size: int):
    source = f"We had sales of {', '.join(f'${1 + at / 100:.2f}' for at in range(size))}"

    assert ("one", "USD") in read_all("We had sales of $1.00", "1.00", source)


def test_accepts_only_the_last_number_when_random_lists_show_the_scale_once():
    rng = random.Random(11)
    for _ in range(150):
        values = [f"{n / 10:.1f}" for n in rng.sample(range(11, 990), rng.randint(2, 6))]
        scale = rng.choice(SCALES[1:])
        joint = rng.choice((" and ", " or ", ", and ", ", or "))
        text = ", ".join(f"${v}" for v in values[:-1]) + f"{joint}${values[-1]} {scale}"
        for value in values[:-1]:
            assert read_all(text, value, text) == set(), (text, value)
        assert (scale, "USD") in read_all(text, values[-1], text), text


@pytest.mark.parametrize(
    ("text", "first", "second", "scale", "unit"),
    [
        ("between $500,000 and $1 million", "500,000", "1", "million", "USD"),
        ("$500,000 to $1 million", "500,000", "1", "million", "USD"),
        ("$500,000-$1 million", "500,000", "1", "million", "USD"),
        ("$5.1 to $5 million", "5.1", "5", "million", "USD"),
        ("fell from $45 to $43 billion", "45", "43", "billion", "USD"),
        ("500,000 to 1 million users", "500,000", "1", "million", "none"),
    ],
)
def test_refuses_the_first_number_when_the_shared_scale_makes_it_larger_than_the_second(
    text: str, first: str, second: str, scale: Scale, unit: Unit
):
    check_refused(text, first)
    check_accepted(text, second, scale, unit)


@pytest.mark.parametrize(
    ("text", "values", "scale", "unit"),
    [
        ("$43.0 to $45.0 billion", ["43.0", "45.0"], "billion", "USD"),
        ("$43.0-$45.0 billion", ["43.0", "45.0"], "billion", "USD"),
        ("$43.0 \u2013 $45.0 billion", ["43.0", "45.0"], "billion", "USD"),
        ("between $43.0 and $45.0 billion", ["43.0", "45.0"], "billion", "USD"),
        ("$4.9 to $5 million", ["4.9", "5"], "million", "USD"),
        ("$43.0 billion to $45.0 billion", ["43.0", "45.0"], "billion", "USD"),
        ("43.0 to 45.0 million units", ["43.0", "45.0"], "million", "none"),
        ("10 to 12%", ["10", "12"], "one", "pct"),
        ("10-12 basis points", ["10", "12"], "one", "bps"),
        ("$5 to $6", ["5", "6"], "one", "USD"),
        ("5 to 6 stores", ["5", "6"], "one", "none"),
    ],
)
def test_accepts_both_numbers_when_a_range_rises(
    text: str, values: list[str], scale: Scale, unit: Unit
):
    for value in values:
        check_accepted(text, value, scale, unit)


JOINTS = (
    *(" or ", " through ", " up to ", " / ", "/", " \u00b1 ", " to approximately ", " to about "),
    *("(1) - ", " (1) - ", "(1) to ", " (1) to "),
)


@pytest.mark.parametrize("joint", JOINTS, ids=ascii)
def test_never_reads_the_first_number_as_scale_one_when_the_joint_leads_to_a_scale(joint: str):
    check_never(f"$43.0{joint}$45.0 billion", "43.0", SCALE_ONE)
    check_never(f"43.0{joint}45.0 million units", "43.0", SCALE_ONE)


@pytest.mark.parametrize("joint", JOINTS, ids=ascii)
def test_never_reads_the_first_number_as_plain_when_the_joint_leads_to_a_rate(joint: str):
    for unit in ("%", " percent", " basis points", " dollars"):
        check_never(f"rose 5{joint}7{unit}", "5", ANY_PLAIN)


@pytest.mark.parametrize("joint", JOINTS, ids=ascii)
def test_refuses_a_larger_first_number_when_the_joint_leads_to_a_scale(joint: str):
    check_refused(f"$500,000{joint}$1 million", "500,000")


@pytest.mark.parametrize("joint", [joint for joint in JOINTS if joint != "/"], ids=ascii)
def test_accepts_the_last_number_when_the_joint_comes_before_it(joint: str):
    check_accepted(f"$43.0{joint}$45.0 billion", "45.0", "billion", "USD")


@pytest.mark.parametrize("joint", [" or ", " through ", " up to ", " to about ", "(1) - "])
def test_accepts_the_last_percent_when_the_joint_comes_before_it(joint: str):
    check_accepted(f"rose 5{joint}7%", "7", "one", "pct")


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("paid $500 million to 3 vendors", "3"),
        ("paid $500 to 3 vendors", "3"),
        ("$5 to 6", "6"),
        ("$5-6", "6"),
        ("$5 million to 12 million users", "12"),
        ("$5 million - 12 million users", "12"),
        ("between $5 billion and 6", "6"),
        ("between $43.0 billion and 45.0", "45.0"),
    ],
)
def test_refuses_the_second_number_when_only_the_first_shows_a_dollar(text: str, value: str):
    check_refused(text, value)


@pytest.mark.parametrize(
    ("text", "value", "scale", "unit"),
    [
        ("paid $500 million to 3 vendors", "500", "million", "USD"),
        ("$5 million to 12 million users", "5", "million", "USD"),
        ("between $43.0 billion and 45.0", "43.0", "billion", "USD"),
        ("$5 to 12%", "12", "one", "pct"),
        ("$5 million to $6 million", "6", "million", "USD"),
        ("$500 million for 3 vendors", "3", "one", "none"),
    ],
)
def test_accepts_the_number_when_it_shows_its_own_unit_beside_a_dollar_amount(
    text: str, value: str, scale: Scale, unit: Unit
):
    check_accepted(text, value, scale, unit)


def test_gives_the_second_number_no_currency_when_only_the_first_has_a_scale():
    first, second = find_numbers("paid $500 million to 3 vendors")

    assert (first.scale, get_flags(first)) == ("million", {"currency"})
    assert (second.text, second.scale, get_flags(second)) == ("3", "one", set())


def test_never_reads_customers_as_dollars_when_an_amount_is_paid_to_them():
    text = "paid $500 to 3 million customers"

    check_never(text, "500", ANY_SCALE)
    check_never(text, "3", ANY_DOLLAR)


@pytest.mark.parametrize("joint", [" to ", " - ", "-", " \u2013 "], ids=ascii)
@pytest.mark.parametrize(
    ("before", "after", "value"),
    [
        ("for the quarter ended June 30", "45% of revenue", "30"),
        ("as of March 31", "43.0 million", "31"),
        *((f"as of {month} 30", "45% of revenue", "30") for month in ("April", "Sept.", "Dec.")),
        ("Note 5", "12% Senior Notes due 2030", "5"),
        ("NOTE 5", "12% Senior Notes due 2030", "5"),
        ("Item 7", "10 million shares outstanding", "7"),
        ("ITEM 7", "10 million shares outstanding", "7"),
        *(
            (f"{label} 7", "10 million shares outstanding", "7")
            for label in ("Section", "Exhibit", "Page", "Part", "Table", "Schedule", "Article")
        ),
    ],
)
def test_never_gives_a_date_or_label_the_unit_of_the_next_number(
    before: str, after: str, value: str, joint: str
):
    check_never(f"{before}{joint}{after}", value, ANY_SCALE | ANY_RATE | ANY_DOLLAR)


@pytest.mark.parametrize(
    ("text", "value", "scale", "unit"),
    [
        ("for the quarter ended June 30 to 45% of revenue", "45", "one", "pct"),
        ("Note 5 - 12% Senior Notes due 2030", "12", "one", "pct"),
        ("as of March 31 to 43.0 million", "43.0", "million", "none"),
        ("Item 7 - 10 million shares outstanding", "10", "million", "none"),
        ("margins of 30 to 45% of revenue", "30", "one", "pct"),
        ("a rise of 5 - 12% in sales", "5", "one", "pct"),
        ("sold 7 - 10 million shares", "7", "million", "none"),
    ],
)
def test_accepts_the_number_when_it_is_not_a_date_or_label(
    text: str, value: str, scale: Scale, unit: Unit
):
    check_accepted(text, value, scale, unit)


def test_never_reads_a_multiple_as_dollars_when_a_dollar_amount_comes_before_it():
    check_never("It returned $5 to 10x", "10", ANY_DOLLAR)


NOTES = (
    *("(in thousands)", "(in millions)", "(in billions)", "(in trillions)", "in millions"),
    *("(in US$ millions)", "(US$ in millions)", "(in $ millions)", "$ in millions"),
    *("(in USD millions)", "(USD in millions)", "($ millions)", "($M)", "($ in M)", "($mm)"),
    *("(millions)", "(dollars in thousands)", "($000)", "(000s)", "(in 000s)", "in 000s"),
    *("(millions of dollars)", "(in millions of dollars)", "(in millions of shares)"),
    *("(in millions, except per share data)", "(in percent)", "(in %)", "(in basis points)"),
)


@pytest.mark.parametrize("change", [str, str.upper, str.lower, str.title], ids=lambda f: f.__name__)
@pytest.mark.parametrize("note", NOTES)
def test_refuses_a_bare_number_when_the_source_holds_a_scale_note(
    note: str, change: Callable[[str], str]
):
    note = change(note)
    quote = "Revenue was $43,000 from 52 stores"

    for source in (
        f"{note} {quote} there",
        f"{note}\n\n{quote} there",
        f"{quote} there.\n\nOther text. {note}",
        f"{quote} there {note}",
    ):
        assert read_all(quote, "43,000", source) == set(), source
        assert read_all(quote, "52", source) == set(), source
    inside = f"Revenue {note} was $43,000 from 52 stores"
    assert read_all(inside, "43,000", inside) == set()
    assert read_all(inside, "52", inside) == set()


@pytest.mark.parametrize(
    ("text", "value", "scale", "unit"),
    [
        ("Revenue was $43.0 billion", "43.0", "billion", "USD"),
        ("We sold 43.0 million units", "43.0", "million", "none"),
        ("Revenue rose 12%", "12", "one", "pct"),
        ("Margins rose 50 bps", "50", "one", "bps"),
        ("Earnings were $1.25 per diluted share", "1.25", "one", "USD"),
        ("Earnings were $1.25 per share", "1.25", "one", "USD"),
    ],
)
def test_accepts_a_number_with_its_own_unit_when_the_source_holds_a_scale_note(
    text: str, value: str, scale: Scale, unit: Unit
):
    for source in (f"(in millions)\n\n{text}", f"{text} there.\n(in millions)"):
        assert (scale, unit) in read_all(text, value, source), source


@pytest.mark.parametrize(
    "other",
    [
        *("in millions of devices", "in thousands of homes", "In billions of transactions"),
        *("for $5 million", "with 5 million users", "and a rise of 12 percent"),
    ],
)
def test_accepts_a_bare_number_when_the_scale_word_is_not_a_note(other: str):
    quote = "We opened 3 stores"

    assert ("one", "count") in read_all(quote, "3", f"{quote} there. Our chips are {other}.")
    assert ("one", "count") in read_all(quote, "3", f"Our chips are {other}.\n\n{quote}")


ROW = "Total | $43.0 billion | 10% | $ | 1.25 | 24,000 | 2026 | (1) | $52"


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=ascii)
@pytest.mark.parametrize("value", ["1.25", "24,000", "2026", "1", "52"])
def test_refuses_a_bare_number_when_it_stands_in_a_table_row(value: str, newline: str):
    source = f"The table is below.{newline}{ROW}{newline}The text goes on."

    assert read_all(ROW, value, source) == set()
    assert read_all(ROW, value, ROW) == set()


@pytest.mark.parametrize(
    ("value", "scale", "unit"), [("43.0", "billion", "USD"), ("10", "one", "pct")]
)
def test_accepts_a_table_cell_when_it_shows_its_own_unit(value: str, scale: Scale, unit: Unit):
    assert (scale, unit) in read_all(ROW, value, f"The table is below.\n{ROW}\nThe text goes on.")


@pytest.mark.parametrize(
    ("quote", "source"),
    [
        ("Stores 52", "Sales | 7\nStores 52 | 61"),
        ("Stores 52", "North | Stores 52"),
        ("There were 52 stores Sales", "There were 52 stores\nSales | 7"),
        ("7 There were 52 stores", "Sales | 7\nThere were 52 stores"),
    ],
)
def test_refuses_a_bare_number_when_the_quote_touches_a_line_with_a_pipe(quote: str, source: str):
    assert read_all(quote, "52", source) == set()


@pytest.mark.parametrize(
    "source",
    [
        "Sales | 7\nThere were 52 stores\nCosts | 8",
        "There were 52 stores\nCosts | 8",
        "Sales | 7\r\nThere were 52 stores",
    ],
)
def test_accepts_a_bare_number_when_only_other_lines_hold_a_pipe(source: str):
    assert ("one", "count") in read_all("There were 52 stores", "52", source)


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("1/2%", ["1", "2", "0.5"]),
        ("1/7%", ["1", "7"]),
        ("71/2%", ["71", "2"]),
        ("5 1/7%", ["7"]),
        ("1/2 million", ["1", "2"]),
        ("3/4 billion dollars", ["3", "4"]),
        ("one-half of 1% per annum", ["1"]),
        ("One-half of 1% per annum", ["1"]),
        ("one half of 1% per annum", ["1"]),
        ("one-quarter of 1 percent", ["1"]),
        ("three-quarters of 1%", ["1"]),
        ("one-tenth of 1%", ["1"]),
        ("1/10 of 1%", ["1", "10"]),
        ("1/2 of 1 percent", ["1", "2"]),
    ],
)
def test_refuses_each_part_when_the_text_states_a_fraction(text: str, values: list[str]):
    check_refused(text, *values)


@pytest.mark.parametrize(
    ("text", "value", "scale", "unit"),
    [
        ("7 1/2%", "7.5", "one", "pct"),
        ("7-1/2%", "7.5", "one", "pct"),
        ("7 1/2 million units", "7.5", "million", "none"),
        ("$7 1/2 billion", "7.5", "billion", "USD"),
        ("2\u00bd%", "2.5", "one", "pct"),
        ("1% per annum", "1", "one", "pct"),
        ("one-half of sales and 1% of costs", "1", "one", "pct"),
    ],
)
def test_accepts_the_number_when_it_is_not_a_part_of_a_fraction(
    text: str, value: str, scale: Scale, unit: Unit
):
    check_accepted(text, value, scale, unit)


@pytest.mark.parametrize("text", ["due 12/27/2026", "due 2026-12-27"])
def test_accepts_each_part_when_the_text_is_a_date(text: str):
    for value in ("12", "27", "2026"):
        check_accepted(text, value)


@pytest.mark.parametrize(
    "text", ["1.2e-9", "1.2e+9", "1.2E-9", "1.2E+9", "5e-9", "1.2e\u22129", "1.2e-10"], ids=ascii
)
def test_gives_no_number_when_the_exponent_has_a_sign(text: str):
    assert find_numbers(f"about {text} there") == []


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("1.2 x 10^9", ["1.2", "10", "9"]),
        ("1.2 \u00d7 10^9", ["1.2", "10", "9"]),
        ("1.2 x 10^-9", ["1.2", "10", "9"]),
        ("1.2 \u00d7 10\u207b\u2079", ["1.2", "10", "9"]),
        ("1.2 \u00d7 10\u2079", ["1.2", "10", "9"]),
        ("5 x 10^12 units", ["5", "10", "12"]),
    ],
    ids=ascii,
)
def test_refuses_each_number_when_the_text_is_a_power_of_ten(text: str, values: list[str]):
    check_refused(text, *values)


@pytest.mark.parametrize("value", ["19", "43.0"])
def test_accepts_the_number_when_a_sign_or_an_x_is_no_exponent(value: str):
    check_accepted("43.0x the level of Phase-19", value)


SEPARATED = [
    ("1'234 million", ["1", "234"]),
    ("1\u2019234 million", ["1", "234"]),
    ("1\u066c234 million", ["1", "234"]),
    ("$1'234 million", ["1", "234"]),
    ("12'345'678 units", ["12", "345", "678"]),
    ("1, 234 million", ["1", "234"]),
    ("43,5 billion", ["43", "5"]),
    ("\u20ac43,5 billion", ["43", "5"]),
    ("1\u066b5 billion", ["1", "5"]),
    ("1.234.567", ["1.234", "567"]),
    ("1.234.567 units", ["1.234", "567"]),
    ("1,234 567", ["1,234", "567"]),
    ("12,34,567", ["12", "34,567"]),
]


@pytest.mark.parametrize(("text", "values"), SEPARATED, ids=ascii)
def test_refuses_each_part_when_the_separator_of_a_number_is_not_read(text: str, values: list[str]):
    check_refused(text, *values)


@pytest.mark.parametrize(
    ("text", "value", "scale"),
    [
        ("1,234 million units", "1,234", "million"),
        ("12,345,678 units", "12,345,678", "one"),
        ("1,234.5 million units", "1,234.5", "million"),
        ("Micron's 234 million units", "234", "million"),
    ],
)
def test_accepts_the_whole_number_when_its_separators_are_read(text: str, value: str, scale: Scale):
    check_accepted(text, value, scale)


def test_never_accepts_a_part_when_random_numbers_have_unread_separators():
    rng = random.Random(36)
    for _ in range(150):
        groups = [str(rng.randint(1, 999)), *(f"{rng.randint(100, 999)}" for _ in range(2))]
        text = rng.choice("'\u2019\u066c").join(groups) + rng.choice((" million", " units", "%"))
        for value in groups:
            assert read_all(text, value, text) == set(), (ascii(text), value)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        *(("43.0 (1)", "1"), ("43.0(1)", "1"), ("43.0 (12)", "12"), ("Revenue(1)", "1")),
        ("$43.0 billion (2)", "2"),
        ("net loss of (5)", "5"),
    ],
)
def test_refuses_the_footnote_mark_when_it_is_one_or_two_digits_in_parentheses(
    text: str, value: str
):
    check_refused(text, value)


@pytest.mark.parametrize(
    ("text", "value", "scale", "unit"),
    [
        ("43.0 (1)", "43.0", "one", "none"),
        ("43.0 (12)", "43.0", "one", "none"),
        ("$43.0 billion (1)", "43.0", "billion", "USD"),
        ("net loss of (123)", "123", "one", "none"),
        ("net loss of (5.2)", "5.2", "one", "none"),
        ("a change of (5)%", "5", "one", "pct"),
        ("$43.0 billion (b)", "43.0", "billion", "USD"),
        ("$43.0 billion(b)", "43.0", "billion", "USD"),
        ("$43.0 billion (k)", "43.0", "billion", "USD"),
        ("$43.0 billion (m)", "43.0", "billion", "USD"),
        ("$43.0 billion (t)", "43.0", "billion", "USD"),
        ("$43.0 billion (a)", "43.0", "billion", "USD"),
        ("12% (b)", "12", "one", "pct"),
        ("12% (m)", "12", "one", "pct"),
        ("$43.0 (Note 1)", "43.0", "one", "USD"),
        ("$43.0 (unaudited)", "43.0", "one", "USD"),
        ("$43.0, up from last year", "43.0", "one", "USD"),
    ],
)
def test_accepts_the_number_when_a_note_without_a_scale_follows(
    text: str, value: str, scale: Scale, unit: Unit
):
    check_accepted(text, value, scale, unit)


@pytest.mark.parametrize(
    "text",
    [
        *("$43.0 (b)", "$43.0 (m)", "43.0 (k)", "$43.0 billion (mm)", "$43.0 billion (bn)"),
        *("$43.0 billion (b) million", "$43.0 billion (B)", "12% (b) million"),
    ],
)
def test_refuses_the_number_when_the_note_can_be_a_second_scale(text: str):
    check_refused(text, "12" if text.startswith("12") else "43.0")


@pytest.mark.parametrize(
    "rest",
    [
        *(" (Note 1) billion", " (unaudited) billion", " (see note 1) billion"),
        *("(Note 1) billion", " (see note 1 below) (2) million", " [see note 1] billion"),
        *(", billion", " tril", " Tril", " milliard", " Milliard", " lacs", " Lacs", " cr", " Cr"),
        *(" MMM", "MMM", " US$ million", " EUR million", " USD million", " (000s)"),
    ],
)
def test_never_reads_scale_one_when_a_scale_word_stands_further_on(rest: str):
    check_never(f"$43.0{rest}", "43.0", SCALE_ONE)
    check_never(f"43.0{rest}", "43.0", SCALE_ONE)


def test_refuses_the_number_when_words_add_a_half_to_it():
    check_refused("5 and a half million", "5")
    check_refused("$5 and a half million", "5")


def test_refuses_the_amount_when_a_note_states_thousands():
    check_refused("$5,200 (000s)", "5,200")


@pytest.mark.parametrize("count", range(1, 13))
def test_refuses_the_cut_number_when_a_scale_follows_any_count_of_notes(count: int):
    notes = "".join(f" ({at})" for at in range(1, count + 1))

    for quote in ("Revenue was 43.0", "Revenue was $43.0"):
        source = f"{quote}{notes} billion"
        assert read_all(quote, "43.0", source) == set()
        assert read_all(source, "43.0", source) & SCALE_ONE == set()


@pytest.mark.parametrize("count", [0, 1, 2])
def test_accepts_the_cut_number_when_the_source_ends_after_the_notes(count: int):
    source = "Revenue was 43.0" + " (1)" * count

    assert ("one", "none") in read_all("Revenue was 43.0", "43.0", source)


@pytest.mark.parametrize(
    "text", ["43.0\u2030", "43.0 \u2030", "43.0 per thousand", "43.0 Per Thousand"], ids=ascii
)
def test_refuses_the_number_when_it_is_a_rate_per_thousand(text: str):
    check_never(text, "43.0", ANY_PLAIN | ANY_RATE)


@pytest.mark.parametrize("text", ["2 full percentage points", "2 full Percentage Points"])
def test_never_reads_a_plain_number_when_a_word_stands_before_percentage_points(text: str):
    check_never(text, "2", ANY_PLAIN)


@pytest.mark.parametrize("text", ["43.0 per unit", "43.0 full years"])
def test_accepts_a_plain_number_when_the_next_words_are_no_rate(text: str):
    check_accepted(text, "43.0")


@pytest.mark.parametrize(
    "text",
    [
        *("$ 43.0 billion", "43.0 million U.S. dollars", "43.0 million US dollars"),
        *("USD 43.0 million", "43.0 million-dollar plant", "43.0 million US$", "43.0 U.S. dollars"),
        *("US$ 43.0 billion", "$ 43.0", "USD 43.0"),
    ],
)
def test_never_reads_another_unit_when_the_us_dollar_is_not_attached(text: str):
    check_never(text, "43.0", ANY_PLAIN | ANY_RATE)


FOREIGN = (
    *("\u20ac{}", "\u20ac {}", "\u00a3{}", "\u00a5{}", "\u20b9{}", "\u20a9{}", "C${}", "A${}"),
    *("HK${}", "NT${}", "S${}", "R${}", "AUS${}", "EUR {}", "GBP {}", "JPY {}", "CHF {}"),
    *("CAD {}", "CAD ${}", "AUD ${}", "HKD ${}", "SGD ${}", "NZD ${}", "TWD ${}"),
    *("Canadian ${}", "Australian ${}", "{} euros", "{} Euros", "{} yen", "{} yuan", "{} EUR"),
    *("{} CAD", "{} Canadian dollars", "{} Swiss francs", "${} Canadian", "${} CAD", "${} AUD"),
    *("${} Australian", "${} Hong Kong", "${} Singapore", "${} New Zealand", "${} Taiwan"),
    *("${} HKD", "${} Canadian dollars"),
)


@pytest.mark.parametrize("form", FOREIGN, ids=ascii)
def test_refuses_the_amount_when_its_currency_is_not_the_us_dollar(form: str):
    check_refused(form.format("43.0 billion"), "43.0")
    check_refused(form.format("43.0 million"), "43.0")


@pytest.mark.parametrize(
    ("text", "scale", "unit"),
    [
        ("$43.0 billion", "billion", "USD"),
        ("US$43.0 billion", "billion", "USD"),
        ("U.S. $43.0 billion", "billion", "USD"),
        ("USD $43.0 billion", "billion", "USD"),
        ("CEO $43.0 billion", "billion", "USD"),
        ("A $43.0 billion charge", "billion", "USD"),
        ("43.0 billion dollars", "billion", "USD"),
        ("43.0 billion USD", "billion", "USD"),
        ("$43.0 million for Canada", "million", "USD"),
        ("43.0 million devices", "million", "none"),
        ("43.0 million", "million", "none"),
    ],
)
def test_accepts_the_amount_when_its_currency_is_certain(text: str, scale: Scale, unit: Unit):
    check_accepted(text, "43.0", scale, unit)


@pytest.mark.parametrize(
    "text",
    [
        *("CAD $6 million", "$6 million CAD", "$6 million Canadian", "Canadian $6 million"),
        *("AUD $6 million", "$6 million Australian", "$6 million Hong Kong", "HKD $6 million"),
    ],
)
def test_reads_no_currency_when_a_foreign_dollar_is_named(text: str):
    (token,) = find_numbers(text)

    assert (token.text, token.scale, get_flags(token)) == ("6", "million", set())


@pytest.mark.parametrize(
    "text", ["USD $6 million", "U.S. $6 million", "CEO $6 million", "A $6 million charge"]
)
def test_reads_the_currency_when_the_word_before_the_dollar_is_not_foreign(text: str):
    (token,) = find_numbers(text)

    assert (token.text, token.scale, get_flags(token)) == ("6", "million", {"currency"})


@pytest.mark.parametrize("text", ["C$5 to $6 million", "CAD $5 to $6 million"])
def test_gives_neither_number_a_currency_when_a_range_starts_with_a_foreign_dollar(text: str):
    assert [(t.text, get_flags(t)) for t in find_numbers(text)] == [("5", set()), ("6", set())]
    check_never(text, "5", ANY_DOLLAR)
    check_never(text, "6", ANY_DOLLAR)


def test_verifies_only_the_written_scale_and_unit_when_amounts_are_random():
    rng = random.Random(5)
    signs = ("$", "US$", "", "\u20ac", "\u00a3", "C$", "HK$")
    for _ in range(400):
        value = f"{rng.randint(1, 999)}.{rng.randint(0, 9)}"
        sign, scale = rng.choice(signs), rng.choice(SCALES)
        text = f"{sign}{value}" + ("" if scale == "one" else f" {scale}")
        readings = read_all(text, value, f"It was {text} there.")
        if sign in ("$", "US$"):
            assert (scale, "USD") in readings, text
            assert readings <= {(scale, unit) for unit in DOLLAR_UNITS}, text
        elif sign:
            assert readings == set(), ascii(text)
        else:
            assert readings == {(scale, unit) for unit in PLAIN_UNITS}, text


@pytest.mark.parametrize(
    ("quote", "rest", "value"),
    [
        ("The gap was 300", " mm wide", "300"),
        ("We bought 3", "M shares", "3"),
        ("Sales were $1.2", ", $1.3 and $1.5 billion", "1.2"),
        ("Sales were between $500,000", " and $1 million", "500,000"),
        ("Sales were $43.0", " through $45.0 billion", "43.0"),
        ("Sales were $43.0", " (Note 1) billion", "43.0"),
        ("Sales were $43.0", " milliard", "43.0"),
        ("Sales were 43.0", " euros", "43.0"),
        ("Sales were 43.0 million", " euros", "43.0"),
        ("Sales were $43.0 million", " Canadian", "43.0"),
        ("Sales were 5", " and a half million", "5"),
        ("The rate was 43.0", "\u2030", "43.0"),
        ("The rate was 1", "/2%", "1"),
        ("The rate rose 2", " full percentage points", "2"),
        ("Backlog was 1", "'234 million", "1"),
        ("It was 1.2", " x 10^9", "1.2"),
        ("It was 85", " 102 118", "85"),
    ],
    ids=ascii,
)
def test_refuses_the_number_when_the_quote_ends_before_the_deciding_text(
    quote: str, rest: str, value: str
):
    assert read_all(quote, value, f"{quote}{rest} there") == set()


@pytest.mark.parametrize(
    ("before", "quote", "value"),
    [
        ("Sales were \u20ac", "43.0 billion there", "43.0"),
        ("Sales were EUR ", "43.0 billion there", "43.0"),
        ("Sales were CAD ", "$43.0 billion there", "43.0"),
        ("The rate was 1/", "2% there", "2"),
        ("The rate was 5 1/", "7% there", "7"),
        ("The rate was one-half of ", "1% per annum", "1"),
        ("Backlog was 1'", "234 million there", "234"),
        ("Backlog was 1, ", "234 million there", "234"),
        ("Backlog was 12,", "34,567 there", "34,567"),
        ("It was 1.2 x 10^", "9 there", "9"),
        ("It was between $5 billion and ", "6 there", "6"),
        ("Sales were 43.0 ", "(1) there", "1"),
        ("It paid $5 million to ", "12 million users", "12"),
    ],
    ids=ascii,
)
def test_refuses_the_number_when_the_quote_starts_after_the_deciding_text(
    before: str, quote: str, value: str
):
    assert read_all(quote, value, f"{before}{quote}") == set()


def test_never_gives_the_day_a_percent_when_the_quote_starts_after_the_month():
    quote = "30 to 45% of revenue"

    assert read_all(quote, "30", f"for the quarter ended June {quote}") & ANY_RATE == set()


def test_refuses_with_number_not_in_quote_when_the_unit_is_not_certain():
    text = "Sales were $1.2, $1.3 and $1.5 billion there"

    result = check_quote(text, text, [NumberClaim(value_text="1.2", unit="USD")])

    assert (result.ok, result.reason) == (False, "number_not_in_quote")
    assert (result.start, result.end, result.numbers) == (0, len(text), [])


BILLIONS = NumberClaim(value_text="43.0", scale="billion", unit="USD")
AMOUNT = "Revenue for the year was $43.0 billion"
LONG_WORDS = {
    "alternating-marks": "a" + "\u0301\u0327" * 100_000,
    "parentheses": "()" * 500_000,
    "open-parentheses": "(" * 1_000_000,
    "one-mark": "\u0301" * 500_000,
    "one-ascii-mark": "*" * 1_000_000,
    "ascii-word": "x" * 1_000_000,
    "cjk-word": "\u4e2d" * 333_334,
}


@pytest.mark.parametrize("joint", [" ", ""], ids=["apart", "joined"])
@pytest.mark.parametrize("word", LONG_WORDS.values(), ids=LONG_WORDS.keys())
def test_checks_the_quote_in_time_when_the_source_holds_one_long_word(word: str, joint: str):
    source = f"{word}{joint}{AMOUNT}"

    started = time.perf_counter()
    result = check_quote(AMOUNT, source, [BILLIONS])
    elapsed = time.perf_counter() - started

    assert (result.start, result.end) == (len(source) - len(AMOUNT), len(source))
    assert result.ok is True
    assert elapsed < 2


@pytest.mark.parametrize("word", ["()" * 500_000, "*" * 1_000_000], ids=["parentheses", "marks"])
def test_checks_the_number_in_time_when_a_long_gap_follows_it(word: str):
    quote = "Revenue for the year was $43.0"

    started = time.perf_counter()
    result = check_quote(
        quote, f"{quote} {word} billion", [NumberClaim(value_text="43.0", unit="USD")]
    )
    elapsed = time.perf_counter() - started

    assert (result.ok, result.start) == (False, 0)
    assert elapsed < 2


@pytest.mark.parametrize(
    "quote",
    [
        (f"{AMOUNT}, up 12% from a year ago. " * 2000)[:100_000].strip(),
        f"{AMOUNT} {'x' * 100_000}",
        f"{'$1.5, ' * 17_000}and {AMOUNT}",
    ],
    ids=["sentences", "one-word", "list"],
)
def test_checks_the_quote_in_time_when_it_has_a_hundred_thousand_characters(quote: str):
    assert len(quote) > 99_990

    started = time.perf_counter()
    result = check_quote(quote, f"It says: {quote} there", [BILLIONS])
    elapsed = time.perf_counter() - started

    assert result.ok is True
    assert elapsed < 2


@pytest.mark.parametrize(
    ("last_line", "accepted"), [("The text ends.", True), ("(in millions)", False)]
)
def test_checks_a_bare_number_in_time_when_the_source_is_one_megabyte(
    last_line: str, accepted: bool
):
    line = "We opened 41 stores in the year and we closed three of them later.\n"
    quote = "At the end of the year we had 52 stores"
    source = f"{quote}.\n{line * (1_000_000 // len(line))}{last_line}"

    started = time.perf_counter()
    result = check_quote(quote, source, [NumberClaim(value_text="52", unit="count")])
    elapsed = time.perf_counter() - started

    assert result.ok is accepted
    assert elapsed < 1


@pytest.mark.parametrize(
    "word",
    [
        *("thou", "mill", "mio", "quadrillion", "lakh", "crore", "dozen", "ppt", "ppts", "pps"),
        *("(abc) billion", "(ab) million", "(bn) devices"),
    ],
)
def test_refuses_the_number_when_a_rare_scale_or_rate_word_follows(word: str):
    check_refused(f"5 {word}", "5")


@pytest.mark.parametrize("text", ["1 456 million", "12 456 million", "123 456 million"])
def test_refuses_each_group_when_the_first_group_has_up_to_three_digits(text: str):
    check_refused(text, *text.split()[:2])


def test_accepts_the_second_number_when_four_digits_follow_a_space():
    check_accepted("in Q3 1 2345 units", "2345")


@pytest.mark.parametrize(
    ("text", "scale", "flags"),
    [
        ("$(5)", "one", {"currency"}),
        ("$(5)m", "million", {"currency"}),
        ("5 USD", "one", {"currency"}),
        ("AUS$5 million", "million", set()),
    ],
)
def test_reads_the_scale_and_currency_when_the_dollar_form_is_rare(
    text: str, scale: Scale, flags: set[str]
):
    (token,) = find_numbers(f"about {text} there")

    assert (token.text, token.scale, get_flags(token)) == ("5", scale, flags)


@pytest.mark.parametrize("bottom", [2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 32, 64, 100])
def test_reads_one_number_when_the_fraction_has_a_common_denominator(bottom: int):
    (token,) = find_numbers(f"the 5 1/{bottom}% notes")

    assert token.value == 5 + Decimal(1) / Decimal(bottom)
    assert token.percent is True


def test_separates_the_fraction_when_its_top_is_zero():
    assert normalise("5\u2189") == "5 0\u20443"
    assert [token.value for token in find_numbers("about 5\u2189 there")] == [Decimal(5)]


def test_counts_the_decimals_of_the_value_when_the_text_is_a_fraction():
    assert [token.decimals for token in find_numbers("5 1/2 and 5 1/4")] == [1, 2]


LONG_DIGITS = "1234567890" * 4


@pytest.mark.parametrize("text", [f"-{LONG_DIGITS}", f"({LONG_DIGITS})"])
def test_keeps_each_digit_when_a_negative_number_has_forty_digits(text: str):
    (token,) = find_numbers(text)

    assert token.value == Decimal(f"-{LONG_DIGITS}")
    assert match_number(NumberClaim(value_text=LONG_DIGITS), [token]) == token
    close = NumberClaim(value_text=f"{LONG_DIGITS[:-1]}1")
    assert match_number(close, [token]) == "number_not_in_quote"


@pytest.mark.parametrize("value_text", ["+5", "(+5)", "(-5)", "-5", "(5)"])
def test_matches_the_claim_when_its_value_has_a_sign(value_text: str):
    (token,) = find_numbers("about 5 there")

    assert match_number(NumberClaim(value_text=value_text), [token]) == token


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Between 5 and 6%", [("one", {"percent"}), ("one", {"percent"})]),
        ("between offices 5 and 6%", [("one", set()), ("one", {"percent"})]),
        ("5 dollars to 6 million", [("one", {"currency"}), ("million", set())]),
        ("5% to 6 million", [("one", {"percent"}), ("million", set())]),
        ("$5 to 6 bps", [("one", {"currency"}), ("one", {"bps"})]),
        ("2,000 to 12%", [("one", {"percent"}), ("one", {"percent"})]),
    ],
)
def test_shares_the_unit_only_when_the_range_leaves_it_open(
    text: str, expected: list[tuple[Scale, set[str]]]
):
    assert [(token.scale, get_flags(token)) for token in find_numbers(text)] == expected


def test_refuses_each_number_when_a_chain_of_ranges_ends_with_an_unread_scale():
    check_refused("5 to 6 to 7 Bn", "5", "6", "7")


def test_refuses_the_number_when_the_quote_cuts_its_unit():
    source = "Margins rose about 5 percentage points"

    assert read_all("Margins rose about 5 percent", "5", source) == set()
    assert ("one", "pct") in read_all(source, "5", source)


def test_finds_a_fraction_when_it_touches_a_number():
    assert find_quote("\u00bd", "a5\u00bd") == (2, 3)


def test_finds_the_quote_when_an_overlapping_match_cuts_a_character():
    assert find_quote("iii", "\u2171\u2171i") == (1, 3)
