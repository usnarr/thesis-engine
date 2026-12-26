from pathlib import Path

import yaml

from thesischeck import evals, llm, store
from thesischeck.demo import DemoClaims

DATASET = Path(__file__).resolve().parent / "cases.yaml"
DEFAULT_MODELS = ["fake/parse"]


def run(session: llm.Session, models: list[str]) -> list[store.EvalResult]:
    dataset = yaml.safe_load(DATASET.read_text(encoding="utf-8"))
    prompt = llm.load_prompt("demo_parse")
    cases = dataset["cases"]
    commit = evals.get_commit()
    results = []
    for model in models or DEFAULT_MODELS:
        config = session.config.model_copy(
            update={"models": session.config.models.model_copy(update={"parse": model})}
        )
        scoped = session.model_copy(update={"config": config})
        passed = 0
        for case in cases:
            filled = llm.fill_prompt(prompt, {"ticker": case["ticker"], "reason": case["reason"]})
            claims = llm.ask(scoped, "parse", filled, DemoClaims)
            passed += len(claims.claims) >= case["min_claims"]
        results.append(
            store.EvalResult(
                eval="demo",
                role="parse",
                model=model,
                prompt_version=prompt.version,
                dataset_version=str(dataset["version"]),
                git_commit=commit,
                score=passed / len(cases),
                n=len(cases),
                metrics={"passed": passed},
                created_at=llm.now(),
            )
        )
    return results
