from typing import Literal

from pydantic import BaseModel

from thesischeck.facts import Fact, Kind, MetricDef, Statement, Unit, Value

Sign = Literal[1, -1]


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


def load_map() -> dict[str, MetricEntry]:
    """Return the bundled metric map, keyed by metric name."""
    raise NotImplementedError


def list_defs() -> list[MetricDef]:
    """Return the public definition of each mapped metric."""
    raise NotImplementedError


def resolve(rows: list[Fact], metric: str) -> list[Value]:
    """Return the values of `metric` from `rows`, using the first tag entry that has data.

    Raise `UnknownMetric` if the map has no such metric.
    """
    raise NotImplementedError
