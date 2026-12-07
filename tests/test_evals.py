from pathlib import Path

import pytest

from thesischeck import evals, llm


class TestLoadEval:
    def test_loads_package_with_run_when_name_exists(self):
        module = evals.load_eval("demo")

        assert callable(module.run)

    @pytest.mark.parametrize("name", ["missing", "../demo", "Demo"])
    def test_raises_when_name_is_not_an_eval(self, name: str):
        with pytest.raises(ValueError, match="No eval named"):
            evals.load_eval(name)

    def test_lists_eval_packages_when_dir_has_them(self, tmp_path: Path):
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "__init__.py").write_text("", encoding="utf-8")
        (tmp_path / "data").mkdir()

        assert evals.list_evals(tmp_path) == ["a"]


class TestRunEval:
    def test_scores_demo_eval_on_fake_model_when_no_model_is_given(self, session: llm.Session):
        [result] = evals.run_eval(session, "demo", [])

        assert result.eval == "demo"
        assert result.model == "fake/parse"
        assert result.score == 1.0
        assert result.n == 2
        assert result.prompt_version == "1"
