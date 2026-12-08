import csv
import datetime as dt
import importlib
import inspect
import subprocess
import tomllib
import types
import typing
from pathlib import Path
from unittest.mock import MagicMock

import duckdb
import httpx
import pytest
from pydantic import BaseModel, ValidationError
from typer.testing import CliRunner

from thesischeck import cli
from thesischeck.config import Config, ConfigError, load_config

ROOT = Path(__file__).resolve().parent.parent
REPO_CONFIG = ROOT / "thesischeck.toml"
UNIVERSE = ROOT / "thesischeck" / "universe.csv"

S1_MODULES = (
    "facts",
    "periods",
    "prices",
    "macro",
    "fetch",
    "edgar",
    "tagmap",
    "companies",
    "api_facts",
    "cli_facts",
)
FUNCTION_MODULES = ("facts", "periods", "prices", "macro", "fetch", "edgar", "tagmap", "companies")
S1_TABLES = ("companies", "facts", "prices", "splits", "macro", "loads", "outbound")
NEW_SECTIONS = ("edgar", "fred", "prices", "sectors", "fetch")
OWNER_SECTORS = {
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
S0_PATHS = {"/health", "/runs", "/runs/{run_id}", "/evals", "/demo"}
NAME_DEFAULTS = {
    "ticker": "NVDA",
    "series": "us10y",
    "series_id": "us10y",
    "metric": "revenue",
    "unit": "USD",
    "fiscal_year": 2025,
    "fiscal_period": "Q3",
}


def load(name: str) -> types.ModuleType:
    return importlib.import_module(f"thesischeck.{name}")


def sample(annotation: object) -> object:
    """Return a plain value for a field annotation."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Literal:
        return args[0]
    if origin in (typing.Union, types.UnionType):
        return sample(next(arg for arg in args if arg is not type(None)))
    if origin is list:
        return []
    if origin is dict:
        return {}
    if annotation is bool:
        return False
    if annotation is int:
        return 1
    if annotation is float:
        return 1.0
    if annotation is str:
        return "x"
    if annotation is dt.datetime:
        return dt.datetime(2025, 1, 2, tzinfo=dt.UTC)
    if annotation is dt.date:
        return dt.date(2025, 1, 2)
    raise AssertionError(f"No sample value for {annotation}")


def build(model: type[BaseModel], **override: object) -> BaseModel:
    """Build a record from field defaults, with known names and overrides applied."""
    values: dict[str, object] = {}
    for name, field in model.model_fields.items():
        if name in override:
            values[name] = override[name]
        elif field.is_required():
            values[name] = NAME_DEFAULTS.get(name) or sample(field.annotation)
    return model.model_validate(values)


class TestConfigDefaults:
    def test_loads_when_file_has_no_s1_section_or_user_agent(self, tmp_path: Path):
        path = tmp_path / "tc.toml"
        path.write_text(
            'store_path = "s"\ncache_path = "c"\n[models]\n'
            + "\n".join(
                f'{role} = "fake/{role}"'
                for role in ("parse", "extract", "research", "write", "chat", "embed")
            )
            + '\njudge = "fake/judge"\n',
            encoding="utf-8",
        )

        config = load_config(path)

        assert config.edgar.user_agent is None

    def test_edgar_defaults(self, config: Config):
        assert config.edgar.user_agent is None
        assert config.edgar.rate_per_s == 10
        assert list(config.edgar.forms) == ["10-K", "10-Q", "10-K/A", "10-Q/A"]

    def test_fetch_defaults(self, config: Config):
        assert config.fetch.offline is False
        assert config.fetch.retries == 3
        assert config.fetch.timeout_s == 30
        assert config.fetch.rate_per_s == 5

    def test_fred_and_prices_defaults(self, config: Config):
        assert config.fred.api_key_env == "FRED_API_KEY"
        assert config.fred.lag_days == 1
        assert config.prices.start == dt.date(2010, 1, 1)

    def test_fred_series_defaults(self, config: Config):
        series = {
            name: (entry.id, entry.scale) if hasattr(entry, "id") else entry
            for name, entry in config.fred.series.items()
        }

        assert set(series) >= {"us10y", "us2y", "us3m", "vix"}
        dump = {name: _series_pair(entry) for name, entry in config.fred.series.items()}
        assert dump["us10y"] == ("DGS10", 0.01)
        assert dump["us2y"] == ("DGS2", 0.01)
        assert dump["us3m"] == ("DGS3MO", 0.01)
        assert dump["vix"] == ("VIXCLS", 1)

    def test_sectors_etf_matches_owner_mapping_in_defaults_and_repo_config(self, config: Config):
        assert len(config.sectors.etf) == 11
        assert dict(config.sectors.etf) == OWNER_SECTORS
        assert dict(load_config(REPO_CONFIG).sectors.etf) == OWNER_SECTORS

    def test_universe_sectors_are_sectors_etf_keys(self, config: Config):
        with UNIVERSE.open(encoding="utf-8", newline="") as handle:
            sectors = {row["sector"] for row in csv.DictReader(handle)}

        assert sectors <= set(config.sectors.etf)

    @pytest.mark.parametrize("section", NEW_SECTIONS)
    def test_fails_when_new_section_has_unknown_key(self, section: str, tmp_path: Path):
        text = REPO_CONFIG.read_text(encoding="utf-8")
        marker = f"[{section}]"
        if marker in text:
            text = text.replace(marker, f"{marker}\nbogus_key = 1\n", 1)
        else:
            text += f"\n{marker}\nbogus_key = 1\n"
        path = tmp_path / "tc.toml"
        path.write_text(text, encoding="utf-8")

        with pytest.raises(ConfigError, match="bogus_key"):
            load_config(path)


def _series_pair(entry: object) -> tuple[object, object]:
    if isinstance(entry, dict):
        return (entry["id"], entry["scale"])
    data = entry.model_dump() if isinstance(entry, BaseModel) else vars(entry)
    ident = next(v for k, v in data.items() if isinstance(v, str))
    scale = next(v for k, v in data.items() if isinstance(v, int | float))
    return (ident, scale)


class TestStoreTables:
    def test_new_store_has_s1_tables(self, con: duckdb.DuckDBPyConnection):
        names = {row[0] for row in con.execute("select table_name from duckdb_tables()").fetchall()}

        assert set(S1_TABLES) <= names

    @pytest.mark.parametrize("table", [t for t in S1_TABLES if t != "outbound"])
    def test_table_has_primary_key(self, con: duckdb.DuckDBPyConnection, table: str):
        rows = con.execute(
            "select constraint_column_names from duckdb_constraints() "
            "where table_name = ? and constraint_type = 'PRIMARY KEY'",
            [table],
        ).fetchall()

        assert len(rows) == 1
        assert len(rows[0][0]) >= 1

    def test_outbound_has_no_primary_key(self, con: duckdb.DuckDBPyConnection):
        exists = con.execute(
            "select count(*) from duckdb_tables() where table_name = 'outbound'"
        ).fetchone()
        rows = con.execute(
            "select 1 from duckdb_constraints() "
            "where table_name = 'outbound' and constraint_type = 'PRIMARY KEY'"
        ).fetchall()

        assert exists == (1,)
        assert rows == []


class TestModules:
    @pytest.mark.parametrize("name", S1_MODULES)
    def test_module_imports(self, name: str):
        assert load(name) is not None

    @pytest.mark.parametrize("name", ["NotLoaded", "UnknownTicker", "UnknownMetric", "LoadResult"])
    def test_facts_reexports_companies_objects(self, name: str):
        assert getattr(load("facts"), name) is getattr(load("companies"), name)

    def test_ac_registered_empty_router_and_app_exist(self):
        assert load("api_facts").router is not None
        assert load("cli_facts").app is not None


class TestRecords:
    @pytest.mark.parametrize(
        ("period", "label"),
        [("Q3", "FY2025Q3"), ("FY", "FY2025"), ("H1", "FY2025H1"), ("M9", "FY2025M9")],
    )
    def test_fact_json_has_fiscal_label(self, period: str, label: str):
        fact = build(load("facts").Fact, fiscal_year=2025, fiscal_period=period)

        assert f'"fiscal_label":"{label}"' in fact.model_dump_json()

    def test_price_bar_json_has_bar_id(self):
        bar = build(load("prices").PriceBar, ticker="NVDA", date=dt.date(2025, 1, 2))

        assert '"bar_id":"price:NVDA:2025-01-02"' in bar.model_dump_json()

    def test_macro_point_json_has_point_id(self):
        point = build(
            load("macro").MacroPoint,
            series="us10y",
            series_id="us10y",
            name="us10y",
            date=dt.date(2025, 1, 2),
        )

        assert '"point_id":"macro:us10y:2025-01-02"' in point.model_dump_json()

    @pytest.mark.parametrize("override", [{"fiscal_period": "Q5"}, {"unit": "EUR"}])
    def test_fact_fails_validation(self, override: dict[str, str]):
        with pytest.raises(ValidationError):
            build(load("facts").Fact, **override)

    def test_coverage_fails_on_unknown_status(self):
        with pytest.raises(ValidationError):
            build(load("companies").Coverage, status="bogus")

    def test_load_result_fails_on_unknown_source(self):
        with pytest.raises(ValidationError):
            build(load("companies").LoadResult, source="bogus")


def public_functions(module: types.ModuleType) -> list[tuple[str, types.FunctionType]]:
    return [
        (name, func)
        for name, func in inspect.getmembers(module, inspect.isfunction)
        if func.__module__ == module.__name__ and not name.startswith("_")
    ]


def stub_cases() -> list[tuple[str, str]]:
    cases = []
    for module_name in FUNCTION_MODULES:
        try:
            funcs = public_functions(load(module_name))
        except ImportError:
            funcs = []
        cases.extend((module_name, name) for name, _ in funcs) if funcs else cases.append(
            (module_name, "")
        )
    return cases


def call_stub(func: types.FunctionType, con, cfg, client):
    named = {"con": con, "cfg": cfg, "config": cfg, "client": client}
    args = []
    kwargs = {}
    for name, param in inspect.signature(func).parameters.items():
        if param.default is not inspect.Parameter.empty or param.kind in (
            param.VAR_POSITIONAL,
            param.VAR_KEYWORD,
        ):
            continue
        value = named.get(name, MagicMock())
        if param.kind is param.KEYWORD_ONLY:
            kwargs[name] = value
        else:
            args.append(value)
    return func(*args, **kwargs)


class TestStubs:
    @pytest.mark.parametrize("module_name", FUNCTION_MODULES)
    def test_module_has_public_functions(self, module_name: str):
        assert public_functions(load(module_name))

    @pytest.mark.parametrize(("module_name", "name"), stub_cases())
    def test_stub_raises_and_makes_no_transport_call(
        self,
        module_name: str,
        name: str,
        con: duckdb.DuckDBPyConnection,
        cfg: Config,
        monkeypatch: pytest.MonkeyPatch,
    ):
        calls: list[object] = []

        def record(self, request, *args, **kwargs):
            calls.append(request)
            raise AssertionError("transport call")

        monkeypatch.setattr(httpx.Client, "send", record)
        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", record)
        func = getattr(load(module_name), name)

        with pytest.raises(NotImplementedError):
            call_stub(func, con, cfg, MagicMock())

        assert calls == []

    def test_fetch_connect_takes_config_first(self):
        params = list(inspect.signature(load("fetch").connect).parameters)

        assert params[0] in ("cfg", "config")


class TestFixtures:
    def test_cfg_is_offline_with_cache_in_tmp(self, cfg: Config, tmp_path: Path):
        assert cfg.fetch.offline is True
        assert tmp_path in cfg.cache_path.parents

    def test_con_is_open_store(self, con: duckdb.DuckDBPyConnection):
        assert con.execute("select 1").fetchone() == (1,)

    def test_client_fixture_is_defined(self, request: pytest.FixtureRequest):
        # In T0 `fetch.connect` is a stub, so building the client raises NotImplementedError.
        with pytest.raises(NotImplementedError):
            request.getfixturevalue("client")

    def test_non_loopback_connection_still_fails(self):
        import socket

        with socket.socket() as sock, pytest.raises(RuntimeError, match="must not open network"):
            sock.connect(("93.184.216.34", 80))


class TestCli:
    def test_help_lists_s0_commands(self):
        result = CliRunner().invoke(cli.build_cli(), ["--help"])

        assert result.exit_code == 0
        for command in ("serve", "demo", "eval", "lock-prompts", "openapi", "phoenix"):
            assert command in result.output

    def test_help_shows_no_cli_facts_group(self):
        runner = CliRunner()

        help_result = runner.invoke(cli.build_cli(), ["--help"])
        group_result = runner.invoke(cli.build_cli(), ["cli_facts", "--help"])

        assert "cli_facts" not in help_result.output
        assert group_result.exit_code != 0

    def test_cli_facts_app_is_registered_without_group_name(self):
        assert load("cli_facts").app.info.name is None
        assert load("cli_facts") in cli.list_app_modules()

    def test_eval_fundamentals_reaches_generic_command(self, tmp_path: Path):
        path = tmp_path / "tc.toml"
        path.write_text(
            'store_path = "s.duckdb"\ncache_path = "c"\n[models]\n'
            + "\n".join(f'{r} = "fake/{r}"' for r in ("parse", "extract", "research", "write"))
            + '\nchat = "fake/chat"\njudge = "fake/judge"\nembed = "fake/embed"\n',
            encoding="utf-8",
        )

        result = CliRunner().invoke(
            cli.build_cli(), ["eval", "fundamentals", "--config", str(path)]
        )

        assert "No such command" not in result.output

    def test_openapi_keeps_s0_paths(self):
        from fastapi.testclient import TestClient

        from thesischeck import serve

        config = load_config(REPO_CONFIG)
        schema = TestClient(serve.create_app(config)).get("/openapi.json").json()

        assert set(schema["paths"]) >= S0_PATHS
        assert load("api_facts").router in [m.router for m in serve.list_router_modules()]


class TestDependencies:
    def test_yfinance_pinned_exactly_and_pandas_listed(self):
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        deps = data["project"]["dependencies"]

        assert any(d.replace(" ", "").lower().startswith("yfinance==") for d in deps)
        assert any(
            d.lower().startswith("pandas") and not d.lower().startswith("pandas-") for d in deps
        )

    def test_lock_file_is_current(self):
        result = subprocess.run(
            ["uv", "lock", "--check"], cwd=ROOT, capture_output=True, text=True, timeout=120
        )

        assert result.returncode == 0, result.stderr
