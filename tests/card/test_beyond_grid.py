import pytest

from thesischeck import metrics, profit
from thesischeck.config import CardConfig

from .acme import QUARTER_COUNT


def test_tax_rate_is_statutory_when_back_is_beyond_the_grid(
    acme: metrics.Inputs, card_cfg: CardConfig
):
    metric = profit.tax_rate(acme, QUARTER_COUNT, cfg=card_cfg)

    assert (metric.value, metric.status) == (0.21, "ok")
    assert metric.warnings == ["tax_rate_statutory"]
    assert (metric.inputs, metric.known_at, metric.period_end) == ([], None, None)


def test_tax_rate_names_tax_when_only_its_series_is_too_short(
    acme: metrics.Inputs, card_cfg: CardConfig
):
    inputs = acme.model_copy(update={"quarters": {**acme.quarters, "tax": []}})

    metric = profit.tax_rate(inputs, cfg=card_cfg)

    assert (metric.value, metric.status) == (None, "unknown")
    assert metric.warnings == ["missing:tax"]


def test_nopat_names_operating_income_when_back_is_beyond_the_grid(
    acme: metrics.Inputs, card_cfg: CardConfig
):
    metric = profit.nopat(acme, QUARTER_COUNT, cfg=card_cfg)

    assert (metric.value, metric.status) == (None, "unknown")
    assert "missing:operating_income" in metric.warnings


def test_invested_capital_names_each_part_when_back_is_beyond_the_grid(acme: metrics.Inputs):
    metric = profit.invested_capital(acme, QUARTER_COUNT)

    assert (metric.value, metric.status) == (None, "unknown")
    assert sorted(metric.warnings) == [
        "leases_missing",
        "missing:cash",
        "missing:debt",
        "missing:equity",
    ]


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [(["not_meaningful"], "not_meaningful"), (["not_meaningful", "unknown"], "unknown")],
)
def test_make_passes_the_upstream_status_on_when_the_caller_has_no_value(
    acme: metrics.Inputs, statuses: list[str], expected: str
):
    spec = metrics.find_spec(profit.SPECS, "roic")
    used = [metrics.make(acme, spec, None, status, [], []) for status in statuses]

    metric = metrics.make(acme, spec, None, "unknown", [], used)

    assert (metric.value, metric.status) == (None, expected)
    assert metric.warnings == ["upstream:roic"]
