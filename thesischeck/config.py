import datetime as dt
import os
import re
import tomllib
from inspect import isclass
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError

CONFIG_ENV = "THESISCHECK_CONFIG"
DEFAULT_CONFIG_PATH = Path("thesischeck.toml")

Role = Literal["parse", "extract", "research", "write", "chat", "judge"]
TOOL_ROLES: tuple[Role, ...] = ("chat", "research")


class ConfigError(ValueError):
    pass


class ConfigFileError(ConfigError):
    """The config file is missing or wrong.

    `reason` holds no path and no text of the file, so a public log may show it. The message
    holds the path and can hold keys of the file.
    """

    def __init__(self, path: Path, detail: str, reason: str) -> None:
        super().__init__(f"Invalid config {path}: {detail}")
        self.reason = reason


def check_path(path: Path) -> Path:
    if "\0" in str(path):
        raise ValueError("the path holds a NUL character")
    return path


FilePath = Annotated[Path, AfterValidator(check_path)]


class Section(BaseModel):
    """Base for a config table. A slice adds its table as a `Config` field with a default."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Models(Section):
    parse: str
    extract: str
    research: str
    write: str
    chat: str
    judge: str
    embed: str

    def for_role(self, role: Role) -> str:
        return getattr(self, role)


class Limits(Section):
    max_steps: int = 8
    max_cost_usd: float = 0.50
    max_tokens: int = 200_000
    timeout_s: float = 120.0


class Edgar(Section):
    user_agent: str | None = None
    rate_per_s: float = 10
    forms: tuple[str, ...] = ("10-K", "10-Q", "10-K/A", "10-Q/A")


class Fetch(Section):
    offline: bool = False
    retries: int = 3
    timeout_s: float = 30
    rate_per_s: float = 5


class Documents(Section):
    max_chars: int = 1500
    max_upload_mb: int = 20
    risk_threshold: float = 0.8
    min_quote_chars: int = 20
    fetch_limit: int = 2


class FredSeries(Section):
    id: str
    scale: float


class Fred(Section):
    api_key_env: str = "FRED_API_KEY"
    lag_days: int = 1
    series: dict[str, FredSeries] = {
        "us10y": FredSeries(id="DGS10", scale=0.01),
        "us2y": FredSeries(id="DGS2", scale=0.01),
        "us3m": FredSeries(id="DGS3MO", scale=0.01),
        "vix": FredSeries(id="VIXCLS", scale=1),
    }


class Prices(Section):
    start: dt.date = dt.date(2010, 1, 1)


class Sectors(Section):
    etf: dict[str, str] = {
        "Communication Services": "XLC",
        "Consumer Discretionary": "XLY",
        "Consumer Staples": "XLP",
        "Energy": "XLE",
        "Financials": "XLF",
        "Health Care": "XLV",
        "Industrials": "XLI",
        "Information Technology": "XLK",
        "Materials": "XLB",
        "Real Estate": "XLRE",
        "Utilities": "XLU",
    }


class CardConfig(Section):
    tax_min: float = 0.0
    tax_max: float = 0.35
    tax_statutory: float = 0.21
    tiny_base: float = 0.01
    forecast_years: int = Field(default=10, ge=5, le=10)
    growth_min: float = -0.10
    growth_max: float = 0.40
    terminal_growth: float = 0.025
    erp: float | None = None
    erp_source: str | None = None
    beta_months: int = 60
    beta_min: float = 0.4
    beta_max: float = 3.0
    kd_spread_max: float = 0.10
    implied_hold_years: int = 5
    residual_years: int = 5
    sample_n: int = 2000
    sample_seed: int = 7
    sd_growth: float = 0.05
    sd_margin: float = 0.03
    sd_capex: float = 0.02
    sd_wacc: float = 0.01
    peers_min: int = 5
    max_age_days: int = 1


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    store_path: FilePath
    cache_path: FilePath
    privacy_mode: Literal["cloud", "local"] = "cloud"
    models: Models
    limits: Limits = Limits()
    edgar: Edgar = Edgar()
    fetch: Fetch = Fetch()
    documents: Documents = Documents()
    fred: Fred = Fred()
    prices: Prices = Prices()
    sectors: Sectors = Sectors()
    card: CardConfig = CardConfig()
    phoenix_base_url: str = "http://127.0.0.1:6006"
    phoenix_dir: FilePath = Path(".phoenix")
    otlp_endpoint: str = "http://127.0.0.1:6006/v1/traces"
    project_name: str = "thesischeck"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: list[str] = ["http://localhost:5173"]

    @model_validator(mode="after")
    def check_judge_differs_from_write(self) -> "Config":
        if normalise_model(self.models.judge) == normalise_model(self.models.write):
            raise PydanticCustomError(
                "judge_and_write_use_the_same_model",
                "judge and write use the same model ({judge}, {write}). "
                "Set a different model for judge.",
                {"judge": self.models.judge, "write": self.models.write},
            )
        return self


def normalise_model(model: str) -> str:
    """Reduce a model string to the model it names.

    Drop the case, the provider route, the Bedrock vendor and revision, and a date or `latest`.
    """
    name = model.strip().lower().rsplit("/", 1)[-1]
    name = re.sub(r"^(?:[a-z-]+\.)+|-v\d+:\d+$", "", name)
    return re.sub(r"[-@](?:\d{8}|\d{4}-\d{2}-\d{2}|latest)$", "", name)


def find_config_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    if override := os.environ.get(CONFIG_ENV):
        return Path(override)
    return DEFAULT_CONFIG_PATH


def find_field(loc: tuple[int | str, ...]) -> tuple[str, type[BaseModel] | None]:
    """Return the names in `loc` that our models define, and the model of the last one.

    A part that no model defines is a key of the file, so it is left out.
    """
    names: list[str] = []
    model: type[BaseModel] | None = Config
    for part in loc:
        field = model.model_fields.get(str(part)) if model else None
        if field is None:
            continue
        names.append(str(part))
        kinds = (field.annotation, *get_args(field.annotation))
        model = next((k for k in kinds if isclass(k) and issubclass(k, BaseModel)), None)
    return ".".join(names), model


def describe_error(error: ValueError) -> str:
    """Return what is wrong with the config file, without any text of the file."""
    if isinstance(error, ValidationError):
        reasons: list[str] = []
        for item in error.errors():
            place, model = find_field(item["loc"])
            if item["type"] == "extra_forbidden" and model is not None:
                section = f"in {place}" if place else "at the top level"
                allowed = ", ".join(model.model_fields)
                reasons.append(f"unknown key {section}. Allowed: {allowed}")
            else:
                reasons.append(f"{place or 'the config'}: {item['type']}")
        return "; ".join(dict.fromkeys(reasons))
    if isinstance(error, UnicodeDecodeError):
        return "not UTF-8 text"
    # The text before the place can quote a key.
    place = re.search(r" \(at (?:line \d+, column \d+|end of document)\)\Z", str(error))
    return f"not valid TOML{place[0] if place else ''}"


def load_config(path: Path | None = None) -> Config:
    """Read the TOML config. Relative paths in it resolve against the config file's directory."""
    config_path = find_config_path(path)
    if not config_path.is_file():
        raise ConfigFileError(config_path, "file not found", "file not found")
    base = config_path.parent
    try:
        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
        for key in ("store_path", "cache_path", "phoenix_dir"):
            if isinstance(raw.get(key), str) and not Path(raw[key]).is_absolute():
                raw[key] = base / raw[key]
        return Config.model_validate(raw)
    except ValueError as error:
        raise ConfigFileError(config_path, str(error), describe_error(error)) from error
