import itertools
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from tracebacks import list_causes

TESTS = Path(__file__).resolve().parent
SCRIPTS = ["fixtures/record_filings.py", "golden/record.py"]
MESSAGE = "zq-exception-text"
FAIL = f"def fail():\n    raise RuntimeError(__file__, {MESSAGE!r})\n"
CATCH = (
    f"{FAIL}try:\n    fail()\nexcept RuntimeError as error:\n    raise KeyError({MESSAGE!r}) from "
)
LOGGER = "import logging\nlogger = logging.getLogger('x')\n"
HANDLER = f"{LOGGER}handler = logging.StreamHandler()\nlogger.addHandler(handler)\n"
END = "raise SystemExit(0)"
# Each text replaces the `httpx` module, so it runs while the script loads its imports.
# Each pattern must match one printed line. `SCRIPT` stands for the path of the script.
CASES = {
    "import error": (
        f"raise ImportError(__file__, {MESSAGE!r})",
        ["Stopped by: ImportError", r"  tests/SCRIPT:\d+ in <module>", r"  httpx\.py:1 in .*"],
    ),
    "interrupt": (
        "import signal\nsignal.raise_signal(signal.SIGINT)",
        ["Stopped by: KeyboardInterrupt", r"  tests/SCRIPT:\d+ in <module>"],
    ),
    "cause": (
        f"{CATCH}error",
        ["Stopped by: KeyError", "Caused by: RuntimeError", r"  httpx\.py:2 in fail"],
    ),
    "hidden context": (
        f"{CATCH}None",
        ["Stopped by: KeyError", "While handling: RuntimeError", r"  httpx\.py:2 in fail"],
    ),
    "site package": (
        f"from pydantic import TypeAdapter\nTypeAdapter(int).validate_python({MESSAGE!r})",
        ["Stopped by: ValidationError", r"  \S*pydantic/type_adapter\.py:\d+ in validate_python"],
    ),
    "error in the report": (
        "class Broken(Exception):\n    @property\n    def __cause__(self):\n"
        "        raise RuntimeError(__file__)\nraise Broken(__file__)",
        [r"Stopped by: the report of the error failed\."],
    ),
    "thread": (
        f"{FAIL}import threading\nthread = threading.Thread(target=fail)\n"
        f"thread.start()\nthread.join()\n{END}",
        ["Error in a thread: RuntimeError", r"  httpx\.py:2 in fail"],
    ),
    "exit handler": (
        f"{FAIL}import atexit\natexit.register(fail)\n{END}",
        ["Error in a cleanup: RuntimeError", r"  httpx\.py:2 in fail"],
    ),
    "finalizer": (
        "class Broken:\n    def __del__(self):\n        raise RuntimeError(__file__)\n"
        f"Broken()\n{END}",
        ["Error in a cleanup: RuntimeError", r"  httpx\.py:3 in __del__"],
    ),
    "warning": (
        f"import warnings\nwarnings.warn(__file__)\n{END}",
        [r"Warning: UserWarning at httpx\.py:2"],
    ),
    "warning through logging": (
        "import logging, warnings\nlogging.basicConfig()\nlogging.captureWarnings(True)\n"
        f"warnings.warn(__file__)\n{END}",
        [r"WARNING:py\.warnings:Log WARNING at \S+:\d+"],
    ),
    "log through the root logger": (
        f"import logging\nlogging.warning(__file__)\n{END}",
        [r"WARNING:root:Log WARNING at httpx\.py:2"],
    ),
    "log with a bad format": (
        f"{LOGGER}logger.warning('%d', __file__)\n{END}",
        [r"Log WARNING at httpx\.py:3"],
    ),
    "log of an exception": (
        f"{HANDLER}try:\n    1 / 0\nexcept ZeroDivisionError:\n"
        f"    logger.exception(__file__)\n{END}",
        [r"Log ERROR at httpx\.py:8"],
    ),
    "log handler that fails": (
        f"{HANDLER}handler.setFormatter(logging.Formatter('%(missing)s'))\n"
        f"logger.warning(__file__)\n{END}",
        ["Error in a log handler: ValueError", r"  \S*__init__\.py:\d+ in emit"],
    ),
}


def run_script(folder: Path, script: str, code: str) -> tuple[int, str]:
    (folder / "httpx.py").write_text(code, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(TESTS / script)],
        env={**os.environ, "PYTHONPATH": str(folder)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    return done.returncode, done.stdout + done.stderr


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize(("code", "patterns"), CASES.values(), ids=CASES)
def test_prints_places_without_path_or_text_when_script_loads(
    tmp_path: Path, script: str, code: str, patterns: list[str]
):
    status, printed = run_script(tmp_path, script, code)

    assert (status == 0) == code.endswith(END)
    lines = printed.splitlines()
    wanted = [pattern.replace("SCRIPT", re.escape(script)) for pattern in patterns]
    assert [p for p in wanted if not any(re.fullmatch(p, line) for line in lines)] == [], printed
    folders = [tmp_path, TESTS.parent, Path.home(), Path(sys.base_prefix)]
    private = [str(folder) for folder in folders] + [folder.as_posix() for folder in folders]
    private += [MESSAGE, tmp_path.name, "Traceback", "Logging error"]
    assert [text for text in private if text.lower() in printed.lower()] == []


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize(
    "code",
    [
        "import sys, threading\nthread = threading.Thread(target=sys.exit)\n"
        f"thread.start()\nthread.join()\n{END}",
        f"import logging\nlogging.Handler().handleError(None)\n{END}",
    ],
    ids=["a thread calls exit", "a log handler reports no error"],
)
def test_prints_nothing_when_there_is_no_error(tmp_path: Path, script: str, code: str):
    assert run_script(tmp_path, script, code) == (0, "")


def test_lists_causes_of_a_cause_once_when_errors_link_in_a_circle():
    first, second, third = RuntimeError("1"), RuntimeError("2"), RuntimeError("3")
    first.__cause__ = second
    second.__context__ = third
    third.__cause__ = first

    # Cut, because the list has no end without the guard.
    found = list(itertools.islice(list_causes(first), 5))

    assert found == [("Caused by", second), ("While handling", third)]
