"""The test company ACME: six calendar years of quarters that end at 2024-12-31."""

import datetime as dt
from collections.abc import Mapping, Sequence

from thesischeck import facts, metrics, periods

TICKER = "ACME"
YEARS = ("T-5", "T-4", "T-3", "T-2", "T-1", "T")
LAST_YEAR = 2024
QUARTER_COUNT = 4 * len(YEARS)
FILING_LAG = dt.timedelta(days=51)
AS_OF = dt.date(2025, 3, 10)
DATA_DATE = dt.date(2025, 2, 20)
MARKET_RETURNS = [0.02, -0.01, 0.03, 0.00, -0.02, 0.01] * 10

Row = tuple[float | None, ...]

# Flow and per-share rows hold year totals. The other rows hold the value of each quarter.
TABLE: dict[str, Row] = {
    "revenue": (400, 450, 512, 640, 800, 1000),
    "gross_profit": (None, None, None, None, 440, 600),
    "rd": (None, None, None, None, 120, 150),
    "sga": (None, None, None, None, 100, 100),
    "operating_income": (None, None, 100, 140.8, 200, 300),
    "da": (None, None, None, None, 40, 50),
    "interest_expense": (None, None, None, None, 10, 10),
    "pretax_income": (None, None, 90, None, 190, 290),
    "tax": (None, None, 18, None, 38, 58),
    "net_income": (None, None, None, None, 152, 232),
    "eps_diluted": (None, None, 1.3425926, None, 1.55, 2.32),
    "sbc": (None, None, None, None, 30, 40),
    "cfo": (None, None, None, None, 220, 320),
    "capex": (None, None, None, 80, 60, 100),
    "shares_diluted": (None, None, 94.2322, None, 98, 100),
    "shares_outstanding": (None, None, None, None, 98, 100),
    "cash": (None, None, 100, None, 150, 200),
    "receivables": (None, None, None, None, 100, 130),
    "inventory": (None, None, None, None, 60, 70),
    "payables": (None, None, None, None, 50, 60),
    "deferred_revenue": (None, None, None, None, 30, 40),
    "ppe_gross": (None, None, 153.6, 192, 240, 300),
    "ppe_net": (None, None, None, None, 200, 250),
    "total_assets": (None, None, None, 1000, 1100, 1300),
    "current_assets": (None, None, None, None, 330, 420),
    "current_liabilities": (None, None, None, None, 150, 175),
    "debt": (None, None, 200, 250, 250, 250),
    "leases": (None, None, 50, None, 50, 50),
    "equity": (None, None, 350, None, 600, 800),
}


def make_acme(changes: Mapping[str, Mapping[str, float | None]] | None = None) -> metrics.Inputs:
    """Return ACME with `changes` applied to the table, for example `{"tax": {"T": 100}}`."""
    quarters: dict[str, list[facts.Value]] = {}
    kinds: dict[str, facts.Kind] = {}
    for definition in facts.list_metrics():
        cells = TABLE.get(definition.name, (None,) * len(YEARS))
        row = {**dict(zip(YEARS, cells, strict=True)), **(changes or {}).get(definition.name, {})}
        quarters[definition.name] = make_quarters(definition, list(row.values()))
        kinds[definition.name] = definition.kind
    return metrics.Inputs(
        ticker=TICKER,
        as_of=AS_OF,
        data_date=DATA_DATE,
        quarters=quarters,
        kinds=kinds,
        market=metrics.Market(
            price=30,
            price_date=DATA_DATE,
            risk_free=0.04,
            risk_free_date=DATA_DATE,
            risk_free_known_at=DATA_DATE,
            returns=[1.2 * change for change in MARKET_RETURNS],
            market_returns=MARKET_RETURNS,
            eps_estimate=2.60,
        ),
    )


def make_quarters(definition: facts.MetricDef, row: Sequence[float | None]) -> list[facts.Value]:
    parts = 4 if definition.kind in periods.SUM_KINDS else 1
    first_year = LAST_YEAR - len(row) + 1
    return [
        make_quarter(definition, first_year + offset, index, None if cell is None else cell / parts)
        for offset, cell in enumerate(row)
        for index in periods.QUARTERS
    ]


def make_quarter(
    definition: facts.MetricDef, year: int, index: int, value: float | None
) -> facts.Value:
    start = dt.date(year, 3 * index - 2, 1)
    after = dt.date(year + 1, 1, 1) if index == 4 else dt.date(year, 3 * index + 1, 1)
    end = after - periods.ONE_DAY
    quarter = periods.QUARTERS[index]
    label = periods.make_label(year, quarter)
    is_point = definition.kind in periods.POINT_KINDS
    return facts.Value(
        ticker=TICKER,
        metric=definition.name,
        value=value,
        unit=definition.unit,
        period="point" if is_point else "Q",
        period_start=None if is_point else start,
        period_end=end,
        fiscal_year=year,
        fiscal_period=quarter,
        fiscal_label=label,
        known_at=None if value is None else end + FILING_LAG,
        formula_id="missing" if value is None else "reported",
        ids=[] if value is None else [make_fact_id(definition.name, label)],
        warnings=[f"missing_input:{definition.name}"] if value is None else [],
    )


def make_fact_id(metric: str, label: str) -> str:
    return f"{metric}-{label}"


def replace_quarter(
    inputs: metrics.Inputs, metric: str, back: int, **update: object
) -> metrics.Inputs:
    """Return a copy of `inputs` with `update` applied to one quarter of `metric`."""
    series = list(inputs.quarters[metric])
    index = len(series) - 1 - back
    series[index] = series[index].model_copy(update=update)
    return inputs.model_copy(update={"quarters": {**inputs.quarters, metric: series}})
