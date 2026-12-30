import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Annotated
from urllib.parse import urlparse

import duckdb
import httpx
import typer
from rich.console import Console

from thesischeck import demo, evals, llm, serve, store
from thesischeck.config import Config, ConfigError, load_config

HEALTH_TIMEOUT_S = 0.5
CLIENT_TIMEOUT_S = 120.0
STORE_IN_USE = "the store is in use by another tc process, or its file is damaged"

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", help="Config file. Default: $THESISCHECK_CONFIG or thesischeck.toml."),
]


def print_error(message: str) -> None:
    # A ticker, a series name or a path may hold text such as "[/red]", so markup stays off.
    Console(stderr=True).print(message, style="red", markup=False, highlight=False, soft_wrap=True)


def fail(message: str, code: int = 1) -> typer.Exit:
    print_error(message)
    return typer.Exit(code=code)


def read_config(path: Path | None) -> Config:
    try:
        return load_config(path)
    except ConfigError as error:
        raise fail(str(error), code=2) from error


@contextmanager
def report_store_error() -> Iterator[None]:
    """Print one line and raise `typer.Exit` if the block cannot open the store file."""
    try:
        yield
    except duckdb.IOException as error:
        raise fail(f"{STORE_IN_USE}: {' '.join(str(error).split())}") from error


@contextmanager
def open_store(config: Config) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a connection to the store file. Raise `typer.Exit` if the file cannot be opened."""
    with report_store_error():
        con = store.connect(config.store_path)
    try:
        yield con
    finally:
        con.close()


def phoenix_env(config: Config) -> dict[str, str]:
    url = urlparse(config.phoenix_base_url)
    return {
        **os.environ,
        "PHOENIX_WORKING_DIR": str(config.phoenix_dir),
        "PHOENIX_HOST": url.hostname or "127.0.0.1",
        "PHOENIX_PORT": str(url.port or 6006),
        "PHOENIX_TELEMETRY_ENABLED": "false",
        "PHOENIX_ALLOW_EXTERNAL_RESOURCES": "false",
    }


def get_client(config: Config) -> httpx.Client | None:
    """Return a client for the `tc serve` API when it answers on the configured host and port.

    Return None when it does not. The caller closes the client.
    """
    client = httpx.Client(
        base_url=f"http://{config.api_host}:{config.api_port}", timeout=CLIENT_TIMEOUT_S
    )
    try:
        response = client.get("/health", timeout=HEALTH_TIMEOUT_S)
        if response.status_code == 200 and response.json().get("status") == "ok":
            return client
    except (httpx.HTTPError, ValueError):
        pass
    client.close()
    return None


def list_app_modules() -> tuple[ModuleType, ...]:
    """Return the modules whose typer `app` joins `tc`. A slice adds one line here."""
    # Slice modules may import cli, so they load inside this function.
    from thesischeck import cli_documents, cli_facts

    return (cli_facts, cli_documents)


def build_cli() -> typer.Typer:
    app = typer.Typer(help="ThesisCheck engine.", no_args_is_help=True, add_completion=False)

    @app.command("serve")
    def serve_command(config_path: ConfigOption = None) -> None:
        """Start the HTTP API."""
        config = read_config(config_path)
        try:
            llm.check_models(config)
        except ConfigError as error:
            raise fail(str(error), code=2) from error
        with report_store_error():
            serve.serve(config)

    @app.command("demo")
    def demo_command(config_path: ConfigOption = None) -> None:
        """Create one run with the fake model: two roles and one tool call."""
        config = read_config(config_path)
        client = get_client(config)
        if client is None:
            with report_store_error():
                run, via = demo.run_demo(config), "store"
        else:
            try:
                response = client.post("/demo")
                response.raise_for_status()
            finally:
                client.close()
            run, via = store.Run.model_validate(response.json()), "api"
        typer.echo(f"run_id    {run.run_id}")
        typer.echo(f"status    {run.status}")
        typer.echo(f"trace_id  {run.trace_id}")
        typer.echo(f"trace_url {serve.trace_url(config.phoenix_base_url, run.trace_id)}")
        typer.echo(f"via       {via}")

    @app.command("eval")
    def eval_command(
        name: Annotated[str, typer.Argument(help="Eval package name in tests/evals/.")],
        model: Annotated[
            list[str] | None, typer.Option("--model", help="Model to evaluate. Repeatable.")
        ] = None,
        config_path: ConfigOption = None,
    ) -> None:
        """Run a named eval and write its eval_results rows."""
        config = read_config(config_path)
        try:
            module = evals.load_eval(name)
        except ValueError as error:
            raise fail(str(error), code=2) from error
        provider = llm.make_tracer_provider(config)
        try:
            with open_store(config) as con:
                tracer = provider.get_tracer("thesischeck")
                try:
                    with llm.open_run(config, con, tracer, kind="eval") as session:
                        results = evals.run_eval(session, module, model or [])
                except (evals.EvalError, ConfigError) as error:
                    raise fail(str(error)) from error
                for result in results:
                    store.write_eval(con, result)
                    typer.echo(
                        f"{result.eval}  {result.model}  prompt {result.prompt_version}  "
                        f"score {result.score:.3f}  n {result.n}"
                    )
        finally:
            provider.shutdown()

    @app.command("lock-prompts")
    def lock_prompts_command(
        check: Annotated[
            bool, typer.Option("--check", help="Check the lock file and write nothing.")
        ] = False,
    ) -> None:
        """Add new prompt versions to prompts/prompts.lock. Fail on a changed text."""
        problems = llm.check_prompts() if check else llm.lock_prompts()
        for problem in problems:
            print_error(problem)
        raise typer.Exit(code=1 if problems else 0)

    @app.command("openapi")
    def openapi_command(config_path: ConfigOption = None) -> None:
        """Print the OpenAPI schema as JSON."""
        config = read_config(config_path)
        sys.stdout.write(json.dumps(serve.create_app(config).openapi(), indent=2) + "\n")

    @app.command("phoenix")
    def phoenix_command(config_path: ConfigOption = None) -> None:
        """Start the local Phoenix process."""
        config = read_config(config_path)
        config.phoenix_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "phoenix.server.main", "serve"]
        raise typer.Exit(code=subprocess.call(command, env=phoenix_env(config)))

    for module in list_app_modules():
        app.add_typer(module.app)
    return app


def main() -> None:
    build_cli()()
