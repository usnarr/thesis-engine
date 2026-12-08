from thesischeck.facts import Value


def derive_quarters(values: list[Value], kind: str) -> list[Value]:
    """Return quarterly values from the reported period values, oldest first.

    A `flow` metric differences the year-to-date values. A `stock` metric keeps the point values.
    """
    raise NotImplementedError


def sum_ttm(quarters: list[Value], kind: str) -> Value:
    """Return the trailing twelve months from the last four quarters.

    A `flow` metric sums the quarters. Other kinds take the latest quarter.
    Raise `NotLoaded` if fewer than four quarters exist.
    """
    raise NotImplementedError
