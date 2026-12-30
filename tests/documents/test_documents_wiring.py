import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.core import TyperGroup
from typer.main import get_command

from thesischeck import cli, serve
from thesischeck.config import Config

from .contract import MODULES, load

ROOT = Path(__file__).resolve().parents[2]
PATHS = {
    "/health": {"get"},
    "/runs": {"get"},
    "/runs/{run_id}": {"get"},
    "/evals": {"get"},
    "/demo": {"post"},
    "/fact-metrics": {"get"},
    "/companies/{ticker}": {"get"},
    "/facts/{ticker}": {"get"},
    "/facts/{ticker}/{metric}": {"get"},
    "/fact/{fact_id}": {"get"},
    "/prices/{ticker}": {"get"},
    "/macro/{name}": {"get"},
    "/coverage": {"get"},
    "/load": {"post"},
}
COMMANDS = {
    "serve",
    "demo",
    "eval",
    "lock-prompts",
    "openapi",
    "phoenix",
    "load",
    "facts",
    "prices",
    "macro",
    "coverage",
}


@pytest.mark.parametrize("name", MODULES)
def test_module_imports_when_it_is_the_first_import_of_a_process(name: str):
    result = subprocess.run(
        [sys.executable, "-c", f"import thesischeck.{name}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr


def test_api_keeps_its_paths_when_the_documents_router_is_listed(config: Config):
    schema = TestClient(serve.create_app(config)).get("/openapi.json").json()

    assert load("api_documents") in serve.list_router_modules()
    assert {path: set(schema["paths"].get(path, {})) for path in PATHS} == PATHS


def test_cli_keeps_its_commands_when_the_documents_app_is_listed():
    root = get_command(cli.build_cli())

    assert load("cli_documents") in cli.list_app_modules()
    assert isinstance(root, TyperGroup)
    assert set(root.commands) >= COMMANDS
    assert [n for n, command in root.commands.items() if isinstance(command, TyperGroup)] == []
