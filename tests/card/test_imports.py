import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "name", ["metrics", "profit", "capex", "forecast", "value", "card", "serve_mcp"]
)
def test_module_imports_when_it_is_first_in_a_process(name: str):
    result = subprocess.run(
        [sys.executable, "-c", f"import thesischeck.{name}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
