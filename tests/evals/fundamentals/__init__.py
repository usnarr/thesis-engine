import tempfile
from pathlib import Path

from thesischeck import evals, llm, store
from thesischeck.config import Config

from . import golden


class NoGolden(evals.EvalError):
    """The golden directory holds no expected file."""


def score(cfg: Config, root: Path = golden.GOLDEN_DIR) -> store.EvalResult:
    """Replay the golden files of `root` and score the expected lines that the engine matches.

    Raise `NoGolden` if `root` holds no expected file, and `ValueError` if a facts load fails.
    """
    expected = golden.list_expected(root)
    if not expected:
        raise NoGolden(
            f"no expected file in {root / 'expected'}. Record the golden files with "
            "tests/golden/record.py, then type the expected lines from the filings."
        )
    with tempfile.TemporaryDirectory() as temp:
        con = store.connect(Path(temp) / "golden.duckdb")
        try:
            with golden.connect(cfg, root, Path(temp) / "cache") as client:
                golden.load(con, client, [e.ticker for e in expected])
            outcomes = [o for e in expected for o in golden.check_ticker(con, e)]
        finally:
            con.close()
    matched = sum(o.status == "matched" for o in outcomes)
    return store.EvalResult(
        eval="fundamentals",
        role="core",
        model="none",
        prompt_version="none",
        dataset_version=golden.hash_dataset(root),
        git_commit=evals.get_commit(),
        score=matched / len(outcomes) if outcomes else 0.0,
        n=len(outcomes),
        metrics=golden.summarize(outcomes),
        created_at=llm.now(),
    )


def run(session: llm.Session, models: list[str]) -> list[store.EvalResult]:
    """Score the golden lines of every expected ticker. The eval calls no model, so it ignores
    `models`."""
    return [score(session.config)]
