import os
import re
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

CONFIG_ENV = "THESISCHECK_CONFIG"
DEFAULT_CONFIG_PATH = Path("thesischeck.toml")

Role = Literal["parse", "extract", "research", "write", "chat", "judge"]
TOOL_ROLES: tuple[Role, ...] = ("chat", "research")


class ConfigError(ValueError):
    pass


class Section(BaseModel):
    """Base for a config table. A slice adds its table as a `Config` field with a default."""

    model_config = ConfigDict(extra="forbid", frozen=True)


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


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    store_path: Path
    cache_path: Path
    privacy_mode: Literal["cloud", "local"] = "cloud"
    models: Models
    limits: Limits = Limits()
    phoenix_base_url: str = "http://127.0.0.1:6006"
    phoenix_dir: Path = Path(".phoenix")
    otlp_endpoint: str = "http://127.0.0.1:6006/v1/traces"
    project_name: str = "thesischeck"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: list[str] = ["http://localhost:5173"]

    @model_validator(mode="after")
    def check_judge_differs_from_write(self) -> "Config":
        if normalise_model(self.models.judge) == normalise_model(self.models.write):
            raise ValueError(
                f"judge and write use the same model ({self.models.judge}, {self.models.write}). "
                "Set a different model for judge."
            )
        return self


def normalise_model(model: str) -> str:
    """Reduce a model string to the model it names: no case, no provider route, no date."""
    name = model.strip().lower().rsplit("/", 1)[-1]
    return re.sub(r"[-@]\d{8}$", "", name)


def find_config_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    if override := os.environ.get(CONFIG_ENV):
        return Path(override)
    return DEFAULT_CONFIG_PATH


def load_config(path: Path | None = None) -> Config:
    """Read the TOML config. Relative paths in it resolve against the config file's directory."""
    config_path = find_config_path(path)
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent
    for key in ("store_path", "cache_path", "phoenix_dir"):
        if key in raw and not Path(raw[key]).is_absolute():
            raw[key] = base / raw[key]
    try:
        return Config.model_validate(raw)
    except ValueError as error:
        raise ConfigError(f"Invalid config {config_path}: {error}") from error
