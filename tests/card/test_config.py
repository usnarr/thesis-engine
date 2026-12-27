from pathlib import Path

import pytest

from thesischeck.config import Config, ConfigError, load_config

BASE = """
store_path = "s"
cache_path = "c"
[models]
parse = "fake/parse"
extract = "fake/extract"
research = "fake/research"
write = "fake/write"
chat = "fake/chat"
judge = "fake/judge"
embed = "fake/embed"
"""
DEFAULTS = {
    "tax_min": 0.0,
    "tax_max": 0.35,
    "tax_statutory": 0.21,
    "tiny_base": 0.01,
    "forecast_years": 10,
    "growth_min": -0.10,
    "growth_max": 0.40,
    "terminal_growth": 0.025,
    "erp": None,
    "erp_source": None,
    "beta_months": 60,
    "beta_min": 0.4,
    "beta_max": 3.0,
    "kd_spread_max": 0.10,
    "implied_hold_years": 5,
    "residual_years": 5,
    "sample_n": 2000,
    "sample_seed": 7,
    "sd_growth": 0.05,
    "sd_margin": 0.03,
    "sd_capex": 0.02,
    "sd_wacc": 0.01,
    "peers_min": 5,
    "max_age_days": 1,
}


def load_text(tmp_path: Path, card: str) -> Config:
    path = tmp_path / "tc.toml"
    path.write_text(BASE + card, encoding="utf-8")
    return load_config(path)


def test_fills_card_defaults_when_file_has_no_card_table(tmp_path: Path):
    assert load_text(tmp_path, "").card.model_dump() == DEFAULTS


def test_keeps_other_defaults_when_card_table_sets_some_keys(tmp_path: Path):
    config = load_text(tmp_path, '[card]\nerp = 0.05\nerp_source = "test"\npeers_min = 3\n')

    assert config.card.model_dump() == {
        **DEFAULTS,
        "erp": 0.05,
        "erp_source": "test",
        "peers_min": 3,
    }


def test_fails_when_card_key_is_unknown(tmp_path: Path):
    with pytest.raises(ConfigError, match=r"card\.bogus_key"):
        load_text(tmp_path, "[card]\nbogus_key = 1\n")


@pytest.mark.parametrize("years", [5, 10])
def test_loads_when_forecast_years_is_at_a_bound(tmp_path: Path, years: int):
    config = load_text(tmp_path, f"[card]\nforecast_years = {years}\n")

    assert config.card.forecast_years == years


@pytest.mark.parametrize("years", [4, 11])
def test_fails_when_forecast_years_is_outside_the_bounds(tmp_path: Path, years: int):
    with pytest.raises(ConfigError, match=r"card\.forecast_years"):
        load_text(tmp_path, f"[card]\nforecast_years = {years}\n")
