import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

CONTENT_PATTERNS = {
    "home path": re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+\w|/home/\w+/|/Users/\w+/"),
    "api key": re.compile(
        r"sk-ant-[\w-]{8,}|sk-[\w-]{20,}|tvly-[\w-]{10,}"
        r"|gh[pous]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
    ),
    "private key": re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
}

PATH_PATTERN = re.compile(
    r"(^|/)(specs|plans|theses|uploads|private)/"
    r"|(^|/)\.env(\.|$)|\.(pem|key|duckdb)$|\.thesis\.yaml$|Plan.*\.md$|(^|/)(AGENTS|CLAUDE)\.md$"
)


@pytest.fixture(scope="module")
def repo_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in out.stdout.splitlines() if line]


@pytest.mark.parametrize(
    "key",
    [
        "sk-proj-" + "Ab1_" * 6,
        "sk-or-v1-" + "0f" * 12,
        "tvly-dev-" + "Ab1" * 4,
    ],
)
def test_matches_api_key_when_key_has_a_hyphenated_prefix(key: str):
    assert CONTENT_PATTERNS["api key"].search(f'key = "{key}"')


def test_holds_no_private_path_when_listing_committable_files(repo_files: list[str]):
    hits = [name for name in repo_files if PATH_PATTERN.search(name)]

    assert hits == []


def test_holds_no_secret_or_home_path_when_reading_committable_files(repo_files: list[str]):
    hits = []
    for name in repo_files:
        if name == "tests/test_leaks.py":
            continue
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        hits += [
            f"{name}: {label}"
            for label, pattern in CONTENT_PATTERNS.items()
            if pattern.search(text)
        ]

    assert hits == []
