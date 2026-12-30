import inspect
from collections.abc import Callable
from typing import Any, get_args, get_type_hints

import pandas as pd
import pytest
from pydantic import BaseModel, ValidationError

from thesischeck import capex, card, facts, forecast, metrics, profit, serve_mcp, value
from thesischeck.config import CardConfig

from .acme import make_acme

Metric = metrics.Metric
METRICS = list[Metric]

# A trailing `?` marks a field that accepts None.
RECORDS: list[tuple[type[BaseModel], str]] = [
    (
        Metric,
        "metric_id ticker name value? unit period period_end? as_of known_at? formula_id inputs "
        "status warnings",
    ),
    (
        metrics.Market,
        "price price_date risk_free risk_free_date risk_free_known_at returns market_returns "
        "eps_estimate?",
    ),
    (metrics.Inputs, "ticker as_of? data_date quarters kinds market?"),
    (
        metrics.MetricSpec,
        "name label module function claim_type unit period formula_id description point_in_time "
        "price_based higher_is_better?",
    ),
    (
        metrics.Rank,
        "name peer_median? peer_percentile? peer_n own_median? own_percentile? own_n warnings",
    ),
    (metrics.RankedMetric, "metric rank?"),
    (metrics.Series, "name period points"),
    (
        profit.Bridge,
        "from_end to_end total? gross? rd? sga? other? status warnings inputs known_at?",
    ),
    (
        capex.Wave,
        "asset_life? legacy_life? years capex_source status warnings inputs known_at?",
    ),
    (forecast.Assumption, "name value source source_ids note"),
    (forecast.Override, "line value by_year source source_ids"),
    (
        forecast.Drivers,
        "revenue growth_start growth_end years fade_from gross_margin rd_share sga_share "
        "other_share tax_rate da? ppe_gross? ppe_net? capex capex_share nwc_share sbc_share "
        "share_change shares base_end assumptions warnings inputs known_at?",
    ),
    (
        forecast.ForecastYear,
        "year period_end revenue revenue_growth gross_margin rd_share sga_share other_share "
        "operating_margin operating_income tax da capex nwc_change sbc fcf fcf_sbc_added "
        "shares_diluted",
    ),
    (
        forecast.Forecast,
        "forecast_id ticker as_of? known_at? scenario years assumptions flags warnings inputs",
    ),
    (
        value.Wacc,
        "value? cost_of_equity? cost_of_debt? beta? risk_free? erp? tax_rate? equity_weight? "
        "debt_weight? status warnings",
    ),
    (
        value.Dcf,
        "value_per_share? enterprise_value? equity_value? terminal_value_share? wacc "
        "terminal_growth status warnings",
    ),
    (value.Grid, "row_name col_name rows cols values"),
    (value.Sample, "n seed failed p5? p25? p50? p75? p95? prob_above_price?"),
    (value.RangeLine, "model label low? mid? high? status note"),
    (
        value.Valuation,
        "valuation_id ticker as_of? known_at? price price_date forecast_scenario wacc multiples "
        "dcf dcf_value? dcf_value_sbc_added? implied_growth? implied_margin? epv? residual_value? "
        "grids sample? prob_above_price? range assumptions warnings inputs",
    ),
    (card.ProfitCard, "metrics history bridge"),
    (card.CapexCard, "metrics history wave"),
    (card.ForecastCard, "scenarios"),
    (card.Card, "ticker as_of? known_at? profit capex forecast valuation warnings"),
]

CHOICES: list[tuple[type[BaseModel], str, set[str]]] = [
    (Metric, "period", {"TTM", "Q", "5Y", "point"}),
    (Metric, "status", {"ok", "not_meaningful", "unknown"}),
    (metrics.Series, "period", {"Q", "TTM"}),
    (capex.Wave, "capex_source", {"guidance", "average_intensity"}),
    (forecast.Assumption, "source", {"history", "guidance", "claim", "config", "bound"}),
    (forecast.Override, "source", {"claim", "guidance"}),
    (forecast.Forecast, "scenario", {"base", "thesis", "wrong"}),
]

NESTED: list[tuple[type[BaseModel], str, object]] = [
    (forecast.Forecast, "years", list[forecast.ForecastYear]),
    (forecast.Forecast, "assumptions", list[forecast.Assumption]),
    (value.Valuation, "multiples", list[metrics.RankedMetric]),
    (value.Valuation, "range", list[value.RangeLine]),
    (value.Grid, "values", list[list[float | None]]),
    (card.ProfitCard, "metrics", list[metrics.RankedMetric]),
    (card.ProfitCard, "history", list[metrics.Series]),
    (card.CapexCard, "metrics", list[metrics.RankedMetric]),
    (card.CapexCard, "history", list[metrics.Series]),
    (card.ForecastCard, "scenarios", list[forecast.Forecast]),
]

SIGNATURES: list[tuple[Callable[..., Any], str, object]] = [
    (metrics.Inputs.q, "(self, metric, back=0)", facts.Value | None),
    (metrics.Inputs.ttm, "(self, metric, back=0)", facts.Value | None),
    (metrics.Inputs.avg, "(self, metric, back=0)", float | None),
    (metrics.load_inputs, "(con, ticker, *, as_of=None, market=True)", metrics.Inputs),
    (metrics.divide, "(num, den, *, tiny_ref=None)", tuple[float | None, str, list[str]]),
    (metrics.grow, "(now, then, years=1.0)", tuple[float | None, str, list[str]]),
    (metrics.percentile, "(history, x)", float | None),
    (metrics.slope, "(xs, ys)", float | None),
    (metrics.make, "(inputs, spec, value, status, warnings, used)", Metric),
    (profit.tax_rate, "(inputs, back=0)", Metric),
    (profit.nopat, "(inputs, back=0)", Metric),
    (profit.invested_capital, "(inputs, back=0)", Metric),
    (profit.roic, "(inputs, back=0)", Metric),
    (profit.margins, "(inputs, back=0, period='TTM')", METRICS),
    (profit.growth, "(inputs, back=0)", METRICS),
    (profit.bridge, "(inputs, back_from=4, back_to=0)", profit.Bridge),
    (profit.returns, "(inputs, back=0, wacc=None)", METRICS),
    (profit.dupont, "(inputs, back=0)", METRICS),
    (profit.quality, "(inputs, back=0)", METRICS),
    (profit.score, "(inputs, back=0)", METRICS),
    (profit.leverage, "(inputs, back=0)", METRICS),
    (capex.project_da, "(da, ppe_gross, ppe_net, capex_now, capex_plan)", list[float]),
    (capex.intensity, "(inputs, back=0)", METRICS),
    (capex.split, "(inputs, back=0)", METRICS),
    (capex.reinvest, "(inputs, back=0)", METRICS),
    (capex.wave, "(inputs, revenue_plan, capex_plan, guided=False)", capex.Wave),
    (capex.allocate, "(inputs, back=0)", METRICS),
    (forecast.derive, "(inputs, years, terminal_growth)", forecast.Drivers),
    (
        forecast.build,
        "(drivers, scenario='base', overrides=(), self_funded_growth=None, best_margin=None)",
        forecast.Forecast,
    ),
    (
        forecast.to_override,
        "(metric, target, window_months, source, source_id)",
        forecast.Override | None,
    ),
    (value.beta, "(returns, market_returns, min_points=24)", tuple[float, list[str]]),
    (value.wacc, "(inputs, erp)", value.Wacc),
    (value.cap_growth, "(terminal_growth, risk_free)", tuple[float, list[str]]),
    (
        value.dcf,
        "(forecast, wacc, terminal_growth, cash, debt, shares, sbc_added=False)",
        value.Dcf,
    ),
    (
        value.reverse_dcf,
        "(drivers, price, wacc, cash, debt, solve='growth', hold_years=5)",
        tuple[float | None, list[str]],
    ),
    (value.epv, "(inputs, wacc)", Metric),
    (value.residual, "(inputs, cost_of_equity, years=5)", Metric),
    (value.multiples, "(inputs)", METRICS),
    (value.grid, "(drivers, wacc, cash, debt)", list[value.Grid]),
    (value.sample, "(drivers, wacc, cash, debt, price, sd, n, seed)", value.Sample),
    (card.list_metrics, "()", list[metrics.MetricSpec]),
    (card.metrics_version, "()", str),
    (card.compute, "(inputs, names=None)", dict[str, Metric]),
    (card.get_metric, "(con, ticker, name, as_of=None)", Metric),
    (card.get_history, "(con, ticker, name, start, end)", METRICS),
    (card.get_panel, "(con, name, dates, tickers=None)", pd.DataFrame),
    (card.rank, "(con, ticker, name, as_of=None)", metrics.Rank),
    (card.get_peers, "(con, ticker, as_of=None)", list[str]),
    (card.resolve, "(con, metric_id)", Metric),
    (
        card.get_forecast,
        "(con, ticker, scenario='base', as_of=None, overrides=())",
        forecast.Forecast,
    ),
    (
        card.get_valuation,
        "(con, ticker, as_of=None, scenario='base', overrides=())",
        value.Valuation,
    ),
    (card.get_card, "(con, ticker, as_of=None, overrides=None)", card.Card),
]

# These read a config value, or call a function that requires `cfg`.
CONFIGURED: list[Callable[..., Any]] = [
    metrics.divide,
    profit.tax_rate,
    profit.nopat,
    profit.roic,
    profit.margins,
    profit.returns,
    profit.score,
    capex.reinvest,
    forecast.derive,
    value.beta,
    value.wacc,
    value.epv,
    card.compute,
    card.get_metric,
    card.get_history,
    card.get_panel,
    card.rank,
    card.get_peers,
    card.resolve,
    card.get_forecast,
    card.get_valuation,
    card.get_card,
    serve_mcp.build,
]


def name_function(item: object) -> str | None:
    return item.__qualname__ if inspect.isfunction(item) else None


def render(params: list[inspect.Parameter]) -> str:
    """Render parameters without annotations."""
    parts: list[str] = []
    for param in params:
        if param.kind is inspect.Parameter.KEYWORD_ONLY and "*" not in parts:
            parts.append("*")
        default = "" if param.default is inspect.Parameter.empty else f"={param.default!r}"
        parts.append(f"{param.name}{default}")
    return "(" + ", ".join(parts) + ")"


def is_nullable(annotation: object) -> bool:
    return type(None) in get_args(annotation)


@pytest.mark.parametrize(("model", "fields"), RECORDS, ids=[m.__name__ for m, _ in RECORDS])
def test_record_has_the_contract_fields(model: type[BaseModel], fields: str):
    actual = {
        name + ("?" if is_nullable(field.annotation) else "")
        for name, field in model.model_fields.items()
    }

    assert actual == set(fields.split())


@pytest.mark.parametrize(
    ("model", "field", "choices"), CHOICES, ids=[f"{m.__name__}.{f}" for m, f, _ in CHOICES]
)
def test_field_allows_only_the_contract_values(
    model: type[BaseModel], field: str, choices: set[str]
):
    assert set(get_args(model.model_fields[field].annotation)) == choices


@pytest.mark.parametrize(
    ("model", "field", "expected"), NESTED, ids=[f"{m.__name__}.{f}" for m, f, _ in NESTED]
)
def test_field_holds_the_shared_record(model: type[BaseModel], field: str, expected: object):
    assert model.model_fields[field].annotation == expected


def test_wave_holds_one_row_per_year():
    row = {"year": 1, "da": 61.7, "da_share": 0.051, "margin_hit": 0.001}

    wave = capex.Wave.model_validate(
        {
            "asset_life": 6.0,
            "legacy_life": 10.0,
            "years": [row],
            "capex_source": "guidance",
            "status": "ok",
            "warnings": [],
            "inputs": [],
            "known_at": None,
        }
    )

    assert wave.model_dump()["years"] == [row]


def test_inputs_refuse_a_kind_that_is_not_a_fact_kind():
    data = make_acme().model_dump()
    data["kinds"]["revenue"] = "bogus"

    with pytest.raises(ValidationError, match="kinds"):
        metrics.Inputs.model_validate(data)


@pytest.mark.parametrize(
    ("func", "expected", "result"), SIGNATURES, ids=[f.__qualname__ for f, _, _ in SIGNATURES]
)
def test_function_has_the_contract_signature(
    func: Callable[..., Any], expected: str, result: object
):
    params = [p for p in inspect.signature(func).parameters.values() if p.name != "cfg"]

    assert render(params) == expected
    assert get_type_hints(func)["return"] == result


@pytest.mark.parametrize("func", CONFIGURED, ids=name_function)
def test_function_requires_the_card_config_as_a_keyword(func: Callable[..., Any]):
    param = inspect.signature(func).parameters["cfg"]

    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty
    assert get_type_hints(func)["cfg"] is CardConfig


def test_value_range_returns_range_lines():
    assert get_type_hints(value.range)["return"] == list[value.RangeLine]


def test_mcp_build_takes_the_store_first():
    assert list(inspect.signature(serve_mcp.build).parameters) == ["con", "cfg"]


def test_forecast_lines_are_closed():
    assert forecast.LINES == (
        "revenue_growth",
        "gross_margin",
        "rd_share",
        "sga_share",
        "operating_margin",
        "tax_rate",
        "capex_share",
        "nwc_share",
        "sbc_share",
        "share_change",
    )
