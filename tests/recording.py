"""The config, the leak check and the JSON format that the two recorder scripts share."""

import getpass
import html
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from html_text import read_html

from thesischeck.config import CONFIG_ENV, Config, ConfigError, ConfigFileError, load_config

ROOT = Path(__file__).resolve().parents[1]
EMAIL = re.compile(r"[\w.%+-]+@[\w.-]*\w")


class Leak(RuntimeError):
    """A recorded file holds a local or private string. The file is not written."""


def read_config() -> Config:
    """Return the config. The message of a `ConfigError` names the variable, not its value."""
    try:
        return load_config()
    except ConfigFileError as error:
        raise ConfigError(
            f"Invalid config file. The variable {CONFIG_ENV} names it. Reason: {error.reason}"
        ) from None


def list_names(agent: str) -> list[str]:
    """Return the text on each side of the email addresses in `agent`, without a contact label."""
    parts = re.split(rf"(?:\w+\s*[:=]\s*)?{EMAIL.pattern}", agent)
    names = [re.sub(r"^\W+|\W+$", "", part) for part in parts]
    # A part without a letter is a version such as `1.0`, and each filing holds that.
    return [name for name in names if any(map(str.isalpha, name))]


def list_private(cfg: Config, key: str | None) -> dict[str, str]:
    """Return the kind of each string that no recorded file may hold, by string.

    The caller never prints the strings.
    """
    home = str(Path.home())
    repo = str(ROOT)
    found = {
        repo: "repo path",
        repo.replace("\\", "/"): "repo path",
        home: "home path",
        home.replace("\\", "/"): "home path",
        getpass.getuser(): "user name",
    }
    agent = (cfg.edgar.user_agent or "").strip()
    if agent:
        found[agent] = "user agent"
        found |= dict.fromkeys(EMAIL.findall(agent), "address")
        found |= dict.fromkeys(list_names(agent), "name in the user agent")
    if key:
        found[key] = "API key"
    return {text: kind for text, kind in found.items() if len(text) >= 3}


def fold(text: str) -> str:
    return " ".join(text.split()).casefold()


def decode_text(data: bytes) -> list[str]:
    try:
        return [data.decode()]
    except UnicodeDecodeError:
        # A filing can be in cp1252. One wrong byte must not hide a UTF-8 string either.
        return [data.decode(encoding, errors="replace") for encoding in ("cp1252", "utf-8")]


def list_json_strings(data: bytes) -> list[str]:
    """Return each string and key of a JSON document, or nothing if `data` is not JSON."""
    try:
        # As pairs, because a dict drops the first value of a duplicate key.
        queue = [json.loads(data, object_pairs_hook=list)]
    # Only these two mean "not JSON". A number that is too long is a plain `ValueError`, and the
    # caller refuses that body.
    except (json.JSONDecodeError, UnicodeDecodeError):
        return []
    found: list[str] = []
    while queue:
        item = queue.pop()
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, list | tuple):
            queue += item
    return found


def list_forms(text: str) -> set[str]:
    """Return `text` as it stands and without its HTML and percent encoding, each folded."""
    page = read_html(text)
    # The HTML reader skips comments and attributes, so `unescape` covers the whole text.
    forms = {text, html.unescape(text), page.title, page.text}
    forms |= {unquote(form) for form in forms}
    return {fold(form) for form in forms}


def check_private(name: str, data: bytes, private: Mapping[str, str]) -> None:
    """Raise `Leak` if `data` holds a key of `private`, also in an encoded form.

    Raise it too if `data` holds a NUL byte or cannot be decoded. The error gives the kind, not
    the string. The search ignores case and the amount of white space.
    """
    if b"\0" in data:
        raise Leak(f"{name} holds a NUL byte, so it is not UTF-8 text. It was not written.")
    items = {fold(item): kind for item, kind in private.items()}
    try:
        for text in dict.fromkeys([*decode_text(data), *list_json_strings(data)]):
            forms = list_forms(text)
            for item, kind in items.items():
                if any(item in form for form in forms):
                    raise Leak(f"{name} would hold a private string ({kind}). It was not written.")
    except (ValueError, RecursionError):
        raise Leak(
            f"{name} cannot be searched for private strings: "
            "a number is too long or the JSON is too deep. It was not written."
        ) from None


def dump_json(data: Any) -> bytes:
    return (json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode()
