import datetime as dt
import tomllib
from importlib import resources
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel

from thesischeck.companies import UnknownMetric
from thesischeck.facts import Fact, Kind, MetricDef, PeriodKind, Statement, Unit, Value

Sign = Literal[1, -1]

_CONFLICT_TOLERANCE = 0.005


class TagEntry(BaseModel):
    tag: str
    sign: Sign = 1


class SumTerm(BaseModel):
    tag: str | None = None
    metric: str | None = None
    sign: Sign = 1
    optional: bool = False


class SumEntry(BaseModel):
    sum: list[SumTerm]


class MetricEntry(BaseModel):
    name: str
    label: str
    statement: Statement
    kind: Kind
    unit: Unit
    entries: list[TagEntry | SumEntry]
    not_applicable_sic: list[str] = []


_PeriodKey = tuple[dt.date | None, dt.date]


class _Hit(NamedTuple):
    value: float
    ids: list[str]
    warnings: list[str]


def load_map() -> dict[str, MetricEntry]:
    """Return the bundled metric map, keyed by metric name, in statement order.

    Raise `ValueError` if the file breaks a rule of the map.
    """
    text = resources.files("thesischeck").joinpath("tagmap.toml").read_text(encoding="utf-8")
    return _parse(tomllib.loads(text))


def list_defs() -> list[MetricDef]:
    """Return the public definition of each mapped metric."""
    return [
        MetricDef(name=m.name, label=m.label, statement=m.statement, kind=m.kind, unit=m.unit)
        for m in load_map().values()
    ]


def resolve(rows: list[Fact], metric: str) -> list[Value]:
    """Return the values of `metric` from `rows`, oldest first, with the bundled map.

    Return one value per period that holds a row of a tag of the metric or of its sum parts.
    In each period, use the newest vintage of each tag. The first entry that resolves, a tag
    or a sum, gives the value. Each row holds the filed value, and the entry applies its sign.
    An entry after the first adds `fallback:<rank>`. A later entry that resolves to a value
    more than 0.5% away adds `tag_conflict`. A sum with a missing optional part adds
    `assumed_zero:<part>`. A period where no entry resolves gives `value = None` and
    `missing_input:<metric>`.
    Raise `UnknownMetric` if the map has no such metric.
    """
    return resolve_with(rows, metric, load_map())


def resolve_with(rows: list[Fact], metric: str, metrics: dict[str, MetricEntry]) -> list[Value]:
    """Return `resolve(rows, metric)` with `metrics`, the result of `load_map`.

    A caller that resolves many metrics passes the map, so the file is parsed once.
    """
    if metric not in metrics:
        raise UnknownMetric(metric)
    return _resolve(rows, metric, metrics)


def _resolve(rows: list[Fact], metric: str, metrics: dict[str, MetricEntry]) -> list[Value]:
    entry = metrics[metric]
    tags = _list_tags(metric, metrics)
    by_id = {row.fact_id: row for row in rows if row.tag in tags}
    periods: dict[_PeriodKey, dict[str, Fact]] = {}
    for row in by_id.values():
        newest = periods.setdefault((row.period_start, row.period_end), {})
        held = newest.get(row.tag)
        if held is None or _get_vintage(row) > _get_vintage(held):
            newest[row.tag] = row

    parts = {
        name: {(v.period_start, v.period_end): v for v in _resolve(rows, name, metrics)}
        for name in _list_parts(entry)
    }

    values = []
    for key in sorted(periods, key=lambda k: (k[1], k[0] or dt.date.min)):
        newest = periods[key]
        nested = {name: values_of.get(key) for name, values_of in parts.items()}
        hits = [_try(item, newest, nested) for item in entry.entries]
        values.append(_build(entry, key, hits, list(newest.values()), by_id))
    return values


def _try(
    item: TagEntry | SumEntry, newest: dict[str, Fact], nested: dict[str, Value | None]
) -> _Hit | None:
    if isinstance(item, TagEntry):
        row = newest.get(item.tag)
        return None if row is None else _Hit(item.sign * row.value, [row.fact_id], [])

    total = 0.0
    ids: list[str] = []
    warnings: list[str] = []
    for term in item.sum:
        part = _try_term(term, newest, nested)
        if part is None:
            if not term.optional:
                return None
            warnings.append(f"assumed_zero:{term.tag or term.metric}")
            continue
        total += term.sign * part.value
        ids += [i for i in part.ids if i not in ids]
        warnings += [w for w in part.warnings if w not in warnings]
    return _Hit(total, ids, warnings) if ids else None


def _try_term(
    term: SumTerm, newest: dict[str, Fact], nested: dict[str, Value | None]
) -> _Hit | None:
    if term.tag is not None:
        row = newest.get(term.tag)
        return None if row is None else _Hit(row.value, [row.fact_id], [])
    value = nested.get(term.metric or "")
    if value is None or value.value is None:
        return None
    # A fallback inside the nested metric is not a fallback of this metric.
    kept = [w for w in value.warnings if not w.startswith("fallback:")]
    return _Hit(value.value, value.ids, kept)


def _build(
    entry: MetricEntry,
    key: _PeriodKey,
    hits: list[_Hit | None],
    found: list[Fact],
    by_id: dict[str, Fact],
) -> Value:
    start, end = key
    rank, hit = next(((i, hit) for i, hit in enumerate(hits) if hit is not None), (0, None))
    if hit is None:
        row = max(found, key=_get_vintage)
        return Value(
            **_describe(row, start),
            metric=entry.name,
            value=None,
            unit=entry.unit,
            period_start=start,
            period_end=end,
            formula_id="missing",
            warnings=[f"missing_input:{entry.name}"],
        )

    used = [by_id[i] for i in hit.ids]
    warnings = [f"fallback:{rank}"] if rank > 0 else []
    warnings += hit.warnings
    later = [other for other in hits[rank + 1 :] if other is not None]
    if any(_differ(hit.value, other.value) for other in later) and "tag_conflict" not in warnings:
        warnings.append("tag_conflict")
    is_sum = isinstance(entry.entries[rank], SumEntry)
    return Value(
        **_describe(max(used, key=_get_vintage), start),
        metric=entry.name,
        value=hit.value,
        unit=entry.unit,
        period_start=start,
        period_end=end,
        known_at=max(row.known_at for row in used),
        formula_id=f"sum:{entry.name}:{rank}" if is_sum else "reported",
        ids=hit.ids,
        warnings=warnings,
    )


def _describe(row: Fact, start: dt.date | None) -> dict[str, Any]:
    period: PeriodKind = "point" if start is None else "FY" if row.fiscal_period == "FY" else "Q"
    return {
        "ticker": row.ticker,
        "period": period,
        "fiscal_year": row.fiscal_year,
        "fiscal_period": row.fiscal_period,
        "fiscal_label": row.fiscal_label,
    }


def _get_vintage(row: Fact) -> tuple[dt.date, str, str]:
    return (row.known_at, row.accession, row.fact_id)


def _differ(first: float, other: float) -> bool:
    if first == other:
        return False
    if first == 0:
        return True
    return abs(first - other) / abs(first) > _CONFLICT_TOLERANCE


def _list_parts(entry: MetricEntry) -> list[str]:
    names = [
        term.metric
        for item in entry.entries
        if isinstance(item, SumEntry)
        for term in item.sum
        if term.metric is not None
    ]
    return list(dict.fromkeys(names))


def _list_tags(metric: str, metrics: dict[str, MetricEntry]) -> set[str]:
    entry = metrics[metric]
    tags: set[str] = set()
    for item in entry.entries:
        if isinstance(item, TagEntry):
            tags.add(item.tag)
        else:
            tags |= {t.tag for t in item.sum if t.tag is not None}
    for name in _list_parts(entry):
        tags |= _list_tags(name, metrics)
    return tags


_METRIC_KEYS = set(MetricEntry.model_fields) - {"name"}
_TAG_KEYS = set(TagEntry.model_fields)
_SUM_KEYS = set(SumEntry.model_fields)
_TERM_KEYS = set(SumTerm.model_fields)


def _parse(raw: dict[str, Any]) -> dict[str, MetricEntry]:
    """Validate a raw map and return it keyed by metric name.

    Raise `ValueError` for an unknown key, an empty metric, a sum without a required part,
    a sum part that names no defined metric, a tag in two metrics, or a cycle of metric parts.
    """
    metrics: dict[str, MetricEntry] = {}
    owner: dict[str, str] = {}
    for name, table in raw.items():
        _check_keys(name, table, _METRIC_KEYS)
        for item in table.get("entries", []):
            _check_keys(name, item, _SUM_KEYS if "sum" in item else _TAG_KEYS)
            for term in item.get("sum", []):
                _check_keys(name, term, _TERM_KEYS)
        entry = MetricEntry(name=name, **table)
        if not entry.entries:
            raise ValueError(f"metric {name} has no entry")
        for item in entry.entries:
            terms = item.sum if isinstance(item, SumEntry) else [SumTerm(tag=item.tag)]
            if all(t.optional for t in terms):
                raise ValueError(f"metric {name} has a sum without a required part")
            for term in terms:
                if (term.tag is None) == (term.metric is None):
                    raise ValueError(f"metric {name} has a sum part without one tag or metric")
                if term.tag is not None and owner.setdefault(term.tag, name) != name:
                    raise ValueError(f"tag {term.tag} is in {owner[term.tag]} and {name}")
        metrics[name] = entry

    for name, entry in metrics.items():
        for part in _list_parts(entry):
            if part not in metrics:
                raise ValueError(f"metric {name} sums the undefined metric {part}")
    for name in metrics:
        _check_cycle(name, metrics, [])
    return metrics


def _check_keys(name: str, table: dict[str, Any], allowed: set[str]) -> None:
    unknown = set(table) - allowed
    if unknown:
        raise ValueError(f"metric {name} has unknown keys: {sorted(unknown)}")


def _check_cycle(name: str, metrics: dict[str, MetricEntry], path: list[str]) -> None:
    if name in path:
        raise ValueError(f"metric parts form a cycle: {' -> '.join([*path, name])}")
    for part in _list_parts(metrics[name]):
        _check_cycle(part, metrics, [*path, name])
