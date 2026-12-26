from pathlib import Path

import pytest

from thesischeck.config import CONFIG_ENV, ConfigError, Limits, load_config, normalise_model

REPO_CONFIG = Path(__file__).resolve().parent.parent / "thesischeck.toml"

MODELS = """
[models]
parse = "fake/parse"
extract = "fake/extract"
research = "fake/research"
write = "fake/write"
chat = "fake/chat"
judge = "{judge}"
embed = "fake/embed"
"""


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "tc.toml"
    path.write_text(
        'store_path = "data/x.duckdb"\ncache_path = "cache"\n' + MODELS.format(judge="fake/judge"),
        encoding="utf-8",
    )
    return path


class TestLoadConfig:
    def test_resolves_relative_paths_against_config_dir_when_file_loads(self, config_file: Path):
        config = load_config(config_file)

        assert config.store_path == config_file.parent / "data" / "x.duckdb"
        assert config.cache_path == config_file.parent / "cache"
        assert config.privacy_mode == "cloud"

    def test_reads_path_from_env_when_no_path_is_given(
        self, config_file: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv(CONFIG_ENV, str(config_file))

        config = load_config()

        assert config.models.judge == "fake/judge"

    def test_loads_repo_config_when_defaults_are_used(self):
        config = load_config(REPO_CONFIG)

        assert config.models.judge != config.models.write

    def test_fails_when_judge_and_write_use_the_same_model(self, tmp_path: Path):
        path = tmp_path / "tc.toml"
        path.write_text(
            'store_path = "s"\ncache_path = "c"\n' + MODELS.format(judge="fake/write"),
            encoding="utf-8",
        )

        with pytest.raises(ConfigError, match="judge and write use the same model"):
            load_config(path)

    def test_fails_when_file_is_missing(self, tmp_path: Path):
        with pytest.raises(ConfigError, match="not found"):
            load_config(tmp_path / "missing.toml")

    def test_fails_when_file_is_not_toml(self, tmp_path: Path):
        path = tmp_path / "tc.toml"
        path.write_text("store_path = \n", encoding="utf-8")

        with pytest.raises(ConfigError, match="Invalid config"):
            load_config(path)

    def test_fails_when_key_is_unknown(self, config_file: Path):
        config_file.write_text(
            config_file.read_text(encoding="utf-8") + '\nunknown_key = "x"\n', encoding="utf-8"
        )

        with pytest.raises(ConfigError, match="unknown_key"):
            load_config(config_file)

    def test_fills_section_defaults_when_table_sets_some_keys(self, config_file: Path):
        config_file.write_text(
            config_file.read_text(encoding="utf-8") + "\n[limits]\nmax_steps = 3\n",
            encoding="utf-8",
        )

        config = load_config(config_file)

        assert config.limits == Limits(max_steps=3)

    def test_fails_when_section_is_unknown(self, config_file: Path):
        config_file.write_text(
            config_file.read_text(encoding="utf-8") + "\n[decide]\nmin_score = 1\n",
            encoding="utf-8",
        )

        with pytest.raises(ConfigError, match="decide"):
            load_config(config_file)

    def test_fails_when_section_key_is_unknown(self, config_file: Path):
        config_file.write_text(
            config_file.read_text(encoding="utf-8") + "\n[limits]\nmax_pages = 3\n",
            encoding="utf-8",
        )

        with pytest.raises(ConfigError, match="max_pages"):
            load_config(config_file)

    @pytest.mark.parametrize(
        "judge",
        [
            "FAKE/WRITE",
            " fake/write ",
            "other/write",
            "write",
            "fake/write-20250929",
        ],
    )
    def test_fails_when_judge_names_write_model_another_way(self, tmp_path: Path, judge: str):
        path = tmp_path / "tc.toml"
        path.write_text(
            'store_path = "s"\ncache_path = "c"\n' + MODELS.format(judge=judge), encoding="utf-8"
        )

        with pytest.raises(ConfigError, match="judge and write use the same model"):
            load_config(path)


class TestNormaliseModel:
    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("anthropic/claude-sonnet-4-5", "claude-sonnet-4-5"),
            (" Anthropic/Claude-Sonnet-4-5 ", "claude-sonnet-4-5"),
            ("openrouter/anthropic/claude-sonnet-4-5", "claude-sonnet-4-5"),
            ("claude-sonnet-4-5-20250929", "claude-sonnet-4-5"),
            ("vertex_ai/claude-sonnet-4-5@20250929", "claude-sonnet-4-5"),
            ("ollama/llama3.1:8b", "llama3.1:8b"),
            ("bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5"),
            ("openai/gpt-4o-2024-08-06", "gpt-4o"),
            ("claude-sonnet-4-5-latest", "claude-sonnet-4-5"),
            ("deepseek/deepseek-v3", "deepseek-v3"),
            ("gemini/gemini-2.5-pro", "gemini-2.5-pro"),
        ],
    )
    def test_returns_bare_model_name_when_string_has_route_or_date(self, model: str, expected: str):
        assert normalise_model(model) == expected
