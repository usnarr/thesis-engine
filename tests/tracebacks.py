"""Keep paths and exception texts off the terminal of a script that a person runs by hand."""

import contextlib
import logging
import os
import sys
import threading
import warnings
from collections.abc import Iterator
from types import TracebackType
from typing import Any, TextIO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/") + "/"


def shorten(path: str) -> str:
    """Return `path` from the repo root, else from `site-packages`, else its file name."""
    path = path.replace("\\", "/")
    if path.lower().startswith(ROOT.lower()):
        return path[len(ROOT) :]
    _, found, rest = path.rpartition("/site-packages/")
    return rest if found else path.rpartition("/")[2]


def list_frames(trace: TracebackType | None) -> Iterator[str]:
    while trace is not None:
        code = trace.tb_frame.f_code
        yield f"  {shorten(code.co_filename)}:{trace.tb_lineno} in {code.co_name}"
        trace = trace.tb_next


def list_causes(error: BaseException) -> Iterator[tuple[str, BaseException]]:
    """Yield each linked exception once, also one that `from None` hides."""
    seen = {id(error)}
    queue = [error]
    while queue:
        error = queue.pop(0)
        for title, linked in (
            ("Caused by", error.__cause__),
            ("While handling", error.__context__),
        ):
            if linked is not None and id(linked) not in seen:
                seen.add(id(linked))
                queue.append(linked)
                yield title, linked


def print_error(
    title: str,
    kind: type[BaseException],
    error: BaseException | None,
    trace: TracebackType | None,
) -> None:
    """Print the type and the frames of an exception and of its causes, without any text of it.

    The text can hold a path or a config value.
    """
    try:
        lines = [f"{title}: {kind.__name__}", *list_frames(trace)]
        for link, linked in list_causes(error) if error is not None else ():
            lines += [f"{link}: {type(linked).__name__}", *list_frames(linked.__traceback__)]
        print("\n".join(lines), file=sys.stderr)
    except BaseException:
        # Python prints a full traceback for an exception that leaves a hook.
        with contextlib.suppress(BaseException):
            print(f"{title}: the report of the error failed.", file=sys.stderr)


def print_uncaught(
    kind: type[BaseException], error: BaseException, trace: TracebackType | None
) -> None:
    print_error("Stopped by", kind, error, trace)


def print_thread_error(args: threading.ExceptHookArgs) -> None:
    if not issubclass(args.exc_type, SystemExit):
        print_error("Error in a thread", args.exc_type, args.exc_value, args.exc_traceback)


def print_cleanup_error(args: "sys.UnraisableHookArgs") -> None:
    print_error("Error in a cleanup", args.exc_type, args.exc_value, args.exc_traceback)


def print_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    print(f"Warning: {category.__name__} at {shorten(filename)}:{lineno}", file=sys.stderr)


def make_record(
    name: str, level: int, pathname: str, lineno: int, *_: Any, **__: Any
) -> logging.LogRecord:
    """Return a record that holds the place of the log call instead of its message."""
    path = shorten(pathname)
    text = f"Log {logging.getLevelName(level)} at {path}:{lineno}"
    return logging.LogRecord(name, level, path, lineno, text, (), None)


def print_log_error(self: logging.Handler, record: logging.LogRecord) -> None:
    kind, error, trace = sys.exc_info()
    if kind is not None:
        print_error("Error in a log handler", kind, error, trace)


def hide() -> None:
    """Replace each place where Python prints a path: exceptions, warnings and log records."""
    sys.excepthook = print_uncaught
    threading.excepthook = print_thread_error
    sys.unraisablehook = print_cleanup_error
    warnings.showwarning = print_warning
    # The factory covers the handlers that a library adds itself.
    logging.setLogRecordFactory(make_record)
    logging.Handler.handleError = print_log_error
