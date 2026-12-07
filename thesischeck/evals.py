import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

from thesischeck import llm, store

REPO_DIR = Path(__file__).resolve().parent.parent
EVALS_DIR = REPO_DIR / "tests" / "evals"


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
    module_name = f"thesischeck_evals.{name}"
    spec = importlib.util.spec_from_file_location(
        module_name, path, submodule_search_locations=[str(path.parent)]
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import the eval {name}.")
    module = importlib.util.module_from_spec(spec)
    # Relative imports inside the eval package need the package in sys.modules.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def run_eval(session: llm.Session, name: str, models: list[str]) -> list[store.EvalResult]:
    """Run the eval `name` on `models`, or on its default models when `models` is empty."""
    return load_eval(name).run(session, models)
