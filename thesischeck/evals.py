import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

from thesischeck import llm, store

REPO_DIR = Path(__file__).resolve().parent.parent
EVALS_DIR = REPO_DIR / "tests" / "evals"
PACKAGE = "thesischeck_evals"


class EvalError(Exception):
    """An eval cannot run on the data it has. The message tells the operator what to do."""


def get_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_DIR, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def list_evals(evals_dir: Path = EVALS_DIR) -> list[str]:
    return sorted(path.parent.name for path in evals_dir.glob("*/__init__.py"))


def load_eval(name: str, evals_dir: Path = EVALS_DIR) -> ModuleType:
    """Import the eval package `tests/evals/<name>/`. Raise ValueError when it does not exist."""
    path = evals_dir / name / "__init__.py"
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not path.is_file():
        raise ValueError(f"No eval named {name}. Evals: {', '.join(list_evals(evals_dir))}.")
    module_name = f"{PACKAGE}.{name}"
    spec = importlib.util.spec_from_file_location(
        module_name, path, submodule_search_locations=[str(path.parent)]
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import the eval {name}.")
    module = importlib.util.module_from_spec(spec)
    # A relative import inside the eval package resolves through both packages in sys.modules.
    if PACKAGE not in sys.modules:
        parent = ModuleType(PACKAGE)
        parent.__path__ = []
        sys.modules[PACKAGE] = parent
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def run_eval(session: llm.Session, module: ModuleType, models: list[str]) -> list[store.EvalResult]:
    """Run the eval package `module` on `models`, or on its default models if `models` is empty."""
    return module.run(session, models)
