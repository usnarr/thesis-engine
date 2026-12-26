from __future__ import annotations

import datetime as dt
import itertools
from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel

# A module import, not a name import: facts may import this module while facts is still loading.
from thesischeck import facts

TOLERANCE = dt.timedelta(days=3)
ONE_DAY = dt.timedelta(days=1)
QUARTER_DAYS = 91.3
MIN_QUARTER_DAYS = 80
MEAN_YEAR_DAYS = 365.25
MIN_YEAR_DAYS = 350
MAX_YEAR_DAYS = 380
# The original 10-K comes within months of the year end. A later filing repeats the year as a
# comparative and carries the fiscal year of that later filing.
MAX_ORIGINAL_FILING_DAYS = 300
ANNUAL_FORMS = ("10-K", "10-K/A")
SUM_TOLERANCE = 0.005
SUM_KINDS = ("flow", "per_share")
POINT_KINDS = ("stock", "cover")
SPLIT_KINDS = ("per_share", "average", "cover")
YTD_PERIODS: dict[int, facts.FiscalPeriod] = {1: "Q1", 2: "H1", 3: "M9", 4: "FY"}
QUARTERS: dict[int, facts.FiscalPeriod] = {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}


class Row(BaseModel):
    """One filed row of a company-facts document. Extra keys are ignored.

    The period functions read only the dates, `form`, `fp`, `fy` and `filed`.
    """

    tag: str
    unit: str
    start: dt.date | None = None
    end: dt.date
    value: float
    accession: str
    form: str
    fp: str | None = None
    fy: int | None = None
    filed: dt.date


class Window(BaseModel):
    """One fiscal year. `end` is None for the open year. `quarter_ends` maps 1 to 3 to a date."""

    fiscal_year: int
    start: dt.date
    end: dt.date | None
    quarter_ends: dict[int, dt.date]


def find_windows(rows: Sequence[Row]) -> list[Window]:
    """Return the fiscal years of one company, oldest first, then the open year.

    A year is a 10-K or 10-K/A row of 350 to 380 days with `fp = "FY"`, filed after its end.
    Its fiscal year is the `fy` of the first filing that reported it.
    If that filing is a later comparative or has no `fy`, the fiscal year counts from the nearest
    year with a usable `fy`. If no year has one, it is the calendar year of the end date.
    Return an empty list when no row makes a year.
    """
    spans: dict[tuple[dt.date, dt.date], list[Row]] = {}
    for row in rows:
        if row.start is None or row.form not in ANNUAL_FORMS or row.fp != "FY":
            continue
        if row.filed > row.end and is_year(row.start, row.end):
            spans.setdefault((row.start, row.end), []).append(row)
    if not spans:
        return []

    trusted: dict[tuple[dt.date, dt.date], int] = {}
    for span, group in spans.items():
        first = min(group, key=lambda row: row.filed)
        if first.fy is not None and (first.filed - span[1]).days <= MAX_ORIGINAL_FILING_DAYS:
            trusted[span] = first.fy

    def find_year(end: dt.date) -> int:
        if not trusted:
            return end.year
        nearest = min(trusted, key=lambda span: abs(span[1] - end))
        return trusted[nearest] + round((end - nearest[1]).days / MEAN_YEAR_DAYS)

    bounds: list[tuple[int, dt.date, dt.date | None]] = [
        (trusted[span] if span in trusted else find_year(span[1]), span[0], span[1])
        for span in sorted(spans, key=lambda span: span[1])
    ]
    last_year, _, last_end = bounds[-1]
    assert last_end is not None
    bounds.append((last_year + 1, last_end + ONE_DAY, None))
    return [
        Window(
            fiscal_year=year,
            start=start,
            end=end,
            quarter_ends=find_quarter_ends(rows, start),
        )
        for year, start, end in bounds
    ]


def find_quarter_ends(rows: Sequence[Row], start: dt.date) -> dict[int, dt.date]:
    """Return the end of quarters 1 to 3 from the year-to-date rows that start at `start`."""
    ends: dict[int, Counter[dt.date]] = {}
    for row in rows:
        if row.start is None or abs(row.start - start) > TOLERANCE:
            continue
        index = count_quarters(row.start, row.end)
        if index is not None:
            ends.setdefault(index, Counter())[row.end] += 1
    return {index: counts.most_common(1)[0][0] for index, counts in sorted(ends.items())}


def label(
    start: dt.date | None, end: dt.date, windows: Sequence[Window]
) -> tuple[int, facts.FiscalPeriod] | None:
    """Return the fiscal year and period of a row, or None when the row fits no period.

    `start` is None for an instant. An instant at a year end is `FY`.
    """
    if start is None:
        return label_instant(end, windows)
    for window in windows:
        found = label_duration(start, end, window)
        if found is not None:
            return window.fiscal_year, found
    return None


def label_instant(end: dt.date, windows: Sequence[Window]) -> tuple[int, facts.FiscalPeriod] | None:
    for window in windows:
        for index, quarter_end in window.quarter_ends.items():
            if is_near(end, quarter_end):
                return window.fiscal_year, QUARTERS[index]
        if window.end is not None and is_near(end, window.end):
            return window.fiscal_year, "FY"
    if windows:
        first = min(windows, key=lambda window: window.start)
        if is_near(end, first.start - ONE_DAY):
            return first.fiscal_year - 1, "FY"
    return None


def label_duration(start: dt.date, end: dt.date, window: Window) -> facts.FiscalPeriod | None:
    if is_near(start, window.start):
        if window.end is not None and is_near(end, window.end):
            return "FY"
        index = count_quarters(start, end)
        return None if index is None else YTD_PERIODS[index]
    ends: dict[int, dt.date | None] = {0: window.start - ONE_DAY, **window.quarter_ends}
    ends[4] = window.end
    for index in (2, 3, 4):
        before, after = ends.get(index - 1), ends.get(index)
        if before is None or after is None:
            continue
        if is_near(start, before + ONE_DAY) and is_near(end, after):
            return QUARTERS[index]
    return None


def derive_quarters(values: list[facts.Value], kind: facts.Kind) -> list[facts.Value]:
    """Return quarterly values from the reported period values, oldest first.

    A `flow` metric differences the year-to-date values.
    A derived quarter gets `mixed_vintages` when a value it subtracts was filed after the total.
    If four quarters miss the fiscal-year value by more than 0.5%, each gets `quarters_do_not_sum`.
    A `per_share` metric derives like a `flow` metric and marks each derived quarter.
    A `stock` or `cover` metric keeps the point values. Its Q4 falls back to the fiscal-year value.
    An `average` metric without a reported Q4 fills the Q4 slot with the fiscal-year value and
    marks it `q4_is_fy_average`.
    A quarter that cannot be derived is left out. Two values for one fiscal period keep the
    one with the newest `known_at`.
    """
    years: dict[int, dict[facts.FiscalPeriod, facts.Value]] = {}
    for value in values:
        if value.fiscal_year is None or value.fiscal_period is None:
            continue
        periods = years.setdefault(value.fiscal_year, {})
        held = periods.get(value.fiscal_period)
        if held is None or get_known_at(value) >= get_known_at(held):
            periods[value.fiscal_period] = value

    quarters: list[facts.Value] = []
    for year in sorted(years):
        if kind in POINT_KINDS:
            quarters += get_point_quarters(year, years[year])
        elif kind == "average":
            quarters += get_average_quarters(year, years[year])
        else:
            quarters += get_sum_quarters(year, years[year], kind)
    return quarters


def get_point_quarters(
    year: int, periods: dict[facts.FiscalPeriod, facts.Value]
) -> list[facts.Value]:
    found: list[facts.Value] = []
    for index, quarter in QUARTERS.items():
        value = periods.get(quarter) or (periods.get("FY") if index == 4 else None)
        if value is not None:
            found.append(label_quarter(value, year, quarter, "point"))
    return found


def get_average_quarters(
    year: int, periods: dict[facts.FiscalPeriod, facts.Value]
) -> list[facts.Value]:
    found: list[facts.Value] = []
    for index, quarter in QUARTERS.items():
        value = periods.get(quarter)
        if value is not None:
            found.append(label_quarter(value, year, quarter, "Q"))
        elif index == 4 and "FY" in periods:
            fiscal = periods["FY"]
            found.append(
                label_quarter(fiscal, year, quarter, "Q").model_copy(
                    update={
                        "formula_id": "q4_fy_average",
                        "warnings": merge([fiscal.warnings, ["q4_is_fy_average"]]),
                    }
                )
            )
    return found


def get_sum_quarters(
    year: int, periods: dict[facts.FiscalPeriod, facts.Value], kind: facts.Kind
) -> list[facts.Value]:
    held = {period: value for period, value in periods.items() if value.value is not None}
    quarters: dict[int, facts.Value] = {}
    for index, quarter in QUARTERS.items():
        reported = held.get(quarter)
        total = held.get(YTD_PERIODS[index])
        if reported is not None:
            quarters[index] = label_quarter(reported, year, quarter, "Q")
        elif index > 1 and total is not None:
            before = held.get(YTD_PERIODS[index - 1])
            parts = [before] if before is not None else [quarters.get(i) for i in range(1, index)]
            if all(part is not None for part in parts):
                formula = "q4_derive" if index == 4 else "ytd_diff"
                derived = subtract(
                    total, [p for p in parts if p is not None], year, quarter, formula
                )
                if kind == "per_share":
                    derived.warnings = merge([derived.warnings, ["derived_eps_approx"]])
                quarters[index] = derived

    fiscal = held.get("FY")
    numbers = [q.value for q in quarters.values() if q.value is not None]
    if (
        fiscal is not None
        and fiscal.value is not None
        and len(numbers) == 4
        and abs(sum(numbers) - fiscal.value) > SUM_TOLERANCE * abs(fiscal.value)
    ):
        for quarter in quarters.values():
            quarter.warnings = merge([quarter.warnings, ["quarters_do_not_sum"]])
    return [quarters[index] for index in sorted(quarters)]


def subtract(
    total: facts.Value,
    parts: list[facts.Value],
    year: int,
    quarter: facts.FiscalPeriod,
    formula: str,
) -> facts.Value:
    inputs = [total, *parts]
    known = [value.known_at for value in inputs if value.known_at is not None]
    numbers = [part.value for part in parts if part.value is not None]
    result = None
    if total.value is not None and len(numbers) == len(parts):
        result = total.value - sum(numbers)
    warnings = merge([value.warnings for value in inputs])
    if any(get_known_at(part) > get_known_at(total) for part in parts):
        warnings = merge([warnings, ["mixed_vintages"]])
    return facts.Value(
        ticker=total.ticker,
        metric=total.metric,
        value=result,
        unit=total.unit,
        period="Q",
        period_start=max(part.period_end for part in parts) + ONE_DAY,
        period_end=total.period_end,
        fiscal_year=year,
        fiscal_period=quarter,
        fiscal_label=make_label(year, quarter),
        known_at=max(known) if known else None,
        formula_id=formula,
        ids=merge([value.ids for value in inputs]),
        warnings=warnings,
    )


def sum_ttm(quarters: list[facts.Value], kind: facts.Kind) -> facts.Value:
    """Return the trailing twelve months that end at the last quarter of `quarters`.

    `quarters` is oldest first and each quarter carries its fiscal year and quarter.
    A `flow` or `per_share` metric sums the four quarters to a `TTM` value.
    If a quarter is missing, has no value or leaves a gap, the sum fails.
    Then `value` and `known_at` are None, `ids` is empty and a `missing_quarter:<label>` warning
    names the quarter.
    Other kinds return the last quarter as a `point` value with `formula_id` `latest`.
    Raise `ValueError` if `quarters` is empty, or if the last value has no fiscal quarter.
    """
    if not quarters:
        raise ValueError("no quarter to sum: pass at least one quarter")
    last = quarters[-1]
    if last.fiscal_year is None or last.fiscal_period not in ("Q1", "Q2", "Q3", "Q4"):
        raise ValueError(f"last value has no fiscal quarter: {last.fiscal_label}")

    last_label = make_label(last.fiscal_year, last.fiscal_period)
    if kind not in SUM_KINDS:
        warnings = list(last.warnings)
        if last.value is None:
            warnings = merge([warnings, [f"missing_quarter:{last_label}"]])
        return last.model_copy(
            update={
                "period": "point",
                "fiscal_label": last_label,
                "formula_id": "latest",
                "warnings": warnings,
            }
        )

    labels: list[tuple[int, str]] = [(last.fiscal_year, last.fiscal_period)]
    while len(labels) < 4:
        labels.insert(0, get_previous(*labels[0]))
    held: dict[tuple[int | None, str | None], facts.Value] = {
        (q.fiscal_year, q.fiscal_period): q for q in quarters
    }
    window = [held.get(key) for key in labels]

    missing = [
        make_label(*key)
        for key, q in zip(labels, window, strict=True)
        if q is None or q.value is None
    ]
    found = [q for q in window if q is not None]
    if not missing:
        missing = find_gaps(found)

    result = None if missing else sum(q.value for q in found if q.value is not None)
    known = [q.known_at for q in found if q.known_at is not None]
    return facts.Value(
        ticker=last.ticker,
        metric=last.metric,
        value=result,
        unit=last.unit,
        period="TTM",
        period_start=None if missing else found[0].period_start,
        period_end=last.period_end,
        fiscal_year=last.fiscal_year,
        fiscal_period=last.fiscal_period,
        fiscal_label=last_label,
        known_at=max(known) if known and not missing else None,
        formula_id="ttm",
        ids=[] if missing else merge([q.ids for q in found]),
        warnings=merge([*(q.warnings for q in found), [f"missing_quarter:{m}" for m in missing]]),
    )


def find_gaps(window: list[facts.Value]) -> list[str]:
    """Return the label of the first quarter after which the window breaks.

    If the window has no break but does not span one year, return the label of its first quarter.
    Else return an empty list.
    """
    for older, newer in itertools.pairwise(window):
        if newer.period_start is None or not is_near(
            newer.period_start, older.period_end + ONE_DAY
        ):
            return [older.fiscal_label or older.period_end.isoformat()]
    first = window[0]
    if first.period_start is None or not is_year(first.period_start, window[-1].period_end):
        return [first.fiscal_label or first.period_end.isoformat()]
    return []


def check_splits(
    value: facts.Value, known: Sequence[dt.date], splits: Sequence[dt.date], kind: facts.Kind
) -> facts.Value:
    """Return `value` with `split_in_window` when a split date lies within the `known` dates.

    `known` holds the `known_at` dates of the inputs. Only `per_share`, `average` and `cover`
    values are checked. The number is never rescaled.
    """
    if kind not in SPLIT_KINDS or not known:
        return value
    oldest, newest = min(known), max(known)
    if any(oldest <= day <= newest for day in splits):
        return value.model_copy(update={"warnings": merge([value.warnings, ["split_in_window"]])})
    return value


def label_quarter(
    value: facts.Value, year: int, quarter: facts.FiscalPeriod, period: facts.PeriodKind
) -> facts.Value:
    return value.model_copy(
        update={
            "period": period,
            "fiscal_year": year,
            "fiscal_period": quarter,
            "fiscal_label": make_label(year, quarter),
            "ids": list(value.ids),
            "warnings": list(value.warnings),
        }
    )


def get_previous(year: int, quarter: str) -> tuple[int, str]:
    index = int(quarter[1])
    return (year - 1, "Q4") if index == 1 else (year, f"Q{index - 1}")


def make_label(year: int | None, period: str | None) -> str:
    return f"FY{year}" if period == "FY" else f"FY{year}{period}"


def merge(lists: Sequence[Sequence[str]]) -> list[str]:
    """Return the items of `lists` in first-seen order, without repeats."""
    return list(dict.fromkeys(item for items in lists for item in items))


def get_known_at(value: facts.Value) -> dt.date:
    return value.known_at or dt.date.min


def count_days(start: dt.date, end: dt.date) -> int:
    return (end - start).days + 1


def count_quarters(start: dt.date, end: dt.date) -> int | None:
    """Return how many quarters, 1 to 3, a year-to-date span covers, or None when it fits none."""
    days = count_days(start, end)
    index = round(days / QUARTER_DAYS)
    return index if 1 <= index <= 3 and days >= MIN_QUARTER_DAYS * index else None


def is_year(start: dt.date, end: dt.date) -> bool:
    return MIN_YEAR_DAYS <= count_days(start, end) <= MAX_YEAR_DAYS


def is_near(day: dt.date, target: dt.date) -> bool:
    return abs(day - target) <= TOLERANCE
