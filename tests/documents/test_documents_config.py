from pathlib import Path

import pytest

from thesischeck.config import ConfigError, load_config

REPO_CONFIG = Path(__file__).resolve().parents[2] / "thesischeck.toml"
ROLES = ("parse", "extract", "research", "write", "chat", "judge", "embed")
DEFAULTS = {
    "max_chars": 1500,
    "max_upload_mb": 20,
    "risk_threshold": 0.8,
    "min_quote_chars": 20,
    "fetch_limit": 2,
}
OTHERS = {
    "max_chars": 900,
    "max_upload_mb": 5,
    "risk_threshold": 0.65,
    "min_quote_chars": 12,
    "fetch_limit": 4,
}


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "tc.toml"
    lines = ['store_path = "s"', 'cache_path = "c"', "[models]"]
    lines += [f'{role} = "fake/{role}"' for role in ROLES]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def add_section(path: Path, values: dict[str, float]) -> None:
    lines = ["[documents]", *(f"{name} = {value}" for name, value in values.items())]
    path.write_text(path.read_text(encoding="utf-8") + "\n".join(lines) + "\n", encoding="utf-8")


def test_uses_the_defaults_when_file_has_no_documents_section(config_file: Path):
    assert load_config(config_file).documents.model_dump() == DEFAULTS


def test_repo_config_has_the_default_values_when_loaded():
    assert load_config(REPO_CONFIG).documents.model_dump() == DEFAULTS


def test_uses_the_file_values_when_section_sets_each_key(config_file: Path):
    add_section(config_file, OTHERS)

    assert load_config(config_file).documents.model_dump() == OTHERS


@pytest.mark.parametrize("key", DEFAULTS)
def test_keeps_the_other_defaults_when_section_sets_one_key(config_file: Path, key: str):
    add_section(config_file, {key: OTHERS[key]})

    documents = load_config(config_file).documents

    assert documents.model_dump() == {**DEFAULTS, key: OTHERS[key]}


def test_fails_when_documents_section_has_an_unknown_key(config_file: Path):
    add_section(config_file, {"bogus_key": 1})

    with pytest.raises(ConfigError, match=r"documents\.bogus_key"):
        load_config(config_file)
