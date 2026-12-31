import datetime as dt
import json
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pytest
from fastapi.testclient import TestClient
from rows import CIK
from typer.testing import CliRunner, Result
from web import Web, get_facts_url

from thesischeck import cli, cli_facts, companies, facts, fetch, macro, prices, serve
from thesischeck.api_facts import LoadSourceName
from thesischeck.companies import LoadResult
from thesischeck.config import load_config

ROLES = ("parse", "extract", "research", "write", "chat", "judge", "embed")
WIDE = {"COLUMNS": "200"}


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    """Write a config with the store and cache paths of the `config` fixture and one FRED series."""
    path = tmp_path / "tc.toml"
    path.write_text(
        "\n".join(
            [
                'store_path = "store.duckdb"',
                'cache_path = "cache"',
                'otlp_endpoint = "http://127.0.0.1:9/v1/traces"',
                "[models]",
                *(f'{role} = "fake/{role}"' for role in ROLES),
                "[fred.series.us10y]",
                'id = "DGS10"',
                "scale = 0.01",
            ]
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture(autouse=True)
def no_server(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "get_client", lambda config: None)
    monkeypatch.setattr(fetch, "connect", web.connect)


def run(runner: CliRunner, config_file: Path, *args: str) -> Result:
    return runner.invoke(
        cli.build_cli(), [*args, "--config", str(config_file)], env=WIDE, catch_exceptions=False
    )


def make_api(handler: Any) -> httpx.Client:
    return httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(handler))


def read_revenue(output: str) -> list[float | None]:
    statements = json.loads(output)
    line = next(line for line in statements["income"] if line["metric"] == "revenue")
    return [cell["value"] for cell in line["cells"]]


class TestFactsCommand:
    def test_prints_statements_of_store_when_json_flag_is_set(
        self, runner: CliRunner, config_file: Path, stocked: duckdb.DuckDBPyConnection
    ):
        as_of = dt.date(2025, 3, 10)
        expected = facts.get_statements(stocked, "TEST", freq="quarter", as_of=as_of, n=4)

        result = run(
            runner, config_file, "facts", "TEST", "--json", "-n", "4", "--as-of", "2025-03-10"
        )

        assert result.exit_code == 0, result.output
        assert json.loads(result.output) == expected.model_dump(mode="json")
        assert read_revenue(result.output) == [150.0, 130.0, 120.0, 100.0]

    def test_prints_three_tables_when_ticker_is_loaded(
        self, runner: CliRunner, config_file: Path, stocked: duckdb.DuckDBPyConnection
    ):
        result = run(runner, config_file, "facts", "TEST", "-n", "4", "--as-of", "2025-03-10")

        assert result.exit_code == 0, result.output
        for title in ("Income statement", "Cash flow statement", "Balance sheet"):
            assert title in result.output
        assert "millions" in result.output
        assert "Diluted EPS (USD/shares)" in result.output
        assert "Diluted weighted average shares (millions)" in result.output
        assert "(shares)" not in result.output
        assert "2.45" in result.output
        assert "n/a missing_input" in result.output

    def test_omits_newest_column_when_as_of_is_before_the_filing(
        self, runner: CliRunner, config_file: Path, stocked: duckdb.DuckDBPyConnection
    ):
        result = run(runner, config_file, "facts", "TEST", "--as-of", "2025-03-09")

        assert "FY2025Q4" not in result.output
        assert "FY2025Q3" in result.output

    @pytest.mark.parametrize(("flag", "freq"), [("--annual", "annual"), ("--ttm", "ttm")])
    def test_reads_frequency_when_flag_is_set(
        self,
        runner: CliRunner,
        config_file: Path,
        stocked: duckdb.DuckDBPyConnection,
        flag: str,
        freq: str,
    ):
        result = run(runner, config_file, "facts", "TEST", flag, "--json")

        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["freq"] == freq

    def test_exits_2_when_annual_and_ttm_are_both_set(self, runner: CliRunner, config_file: Path):
        result = run(runner, config_file, "facts", "TEST", "--annual", "--ttm")

        assert result.exit_code == 2

    def test_exits_2_when_as_of_is_not_a_date(self, runner: CliRunner, config_file: Path):
        result = run(runner, config_file, "facts", "TEST", "--as-of", "bad")

        assert result.exit_code == 2

    def test_exits_1_with_one_line_naming_ticker_when_source_has_no_ticker_list(
        self, runner: CliRunner, config_file: Path
    ):
        result = run(runner, config_file, "facts", "ZZZZ")

        assert result.exit_code == 1
        assert len(result.output.strip().splitlines()) == 1
        assert "ZZZZ" in result.output

    def test_exits_1_naming_ticker_when_ticker_is_unknown(
        self, runner: CliRunner, config_file: Path, stocked: duckdb.DuckDBPyConnection
    ):
        result = run(runner, config_file, "facts", "ZZZZ")

        assert result.exit_code == 1
        assert "ZZZZ" in result.output

    def test_exits_1_with_one_line_naming_reason_when_load_of_ticker_fails(
        self, runner: CliRunner, config_file: Path, source: Web
    ):
        result = run(runner, config_file, "facts", "OTHER")

        assert result.exit_code == 1
        assert len(result.output.strip().splitlines()) == 1
        assert "OTHER" in result.output
        assert "error:not_found" in result.output

    def test_says_in_help_that_it_loads_when_store_has_no_facts(
        self, runner: CliRunner, config_file: Path
    ):
        result = run(runner, config_file, "facts", "--help")

        assert "Load the facts first when the store has none for the ticker." in result.output

    def test_loads_then_prints_when_ticker_has_no_data(
        self, runner: CliRunner, config_file: Path, source: Web
    ):
        result = run(runner, config_file, "facts", "TEST", "--json", "-n", "1")

        assert result.exit_code == 0, result.output
        assert read_revenue(result.output) == [150.0]
        assert get_facts_url(CIK) in source.list_urls()

    def test_loads_through_api_when_server_runs(
        self,
        runner: CliRunner,
        config_file: Path,
        source: Web,
        monkeypatch: pytest.MonkeyPatch,
    ):
        api = TestClient(serve.create_app(load_config(config_file)))
        posts: list[str] = []
        post = api.post
        monkeypatch.setattr(api, "post", lambda url, **kw: posts.append(url) or post(url, **kw))
        monkeypatch.setattr(cli, "get_client", lambda config: api)

        result = run(runner, config_file, "facts", "TEST", "--json", "-n", "1")

        assert result.exit_code == 0, result.output
        assert posts == ["/load"]
        assert read_revenue(result.output) == [150.0]


class TestLoadCommand:
    @pytest.fixture
    def seen(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
        calls: list[tuple[str, Any]] = []

        def make(source: LoadSourceName):
            def fake(con, client, tickers, *args, **kwargs):
                calls.append((source, {"tickers": tickers, **kwargs}))
                return [
                    LoadResult(
                        source=source,
                        key="TEST",
                        skipped=False,
                        rows_added=3,
                        rows_total=5,
                        dropped={"dupe": 2},
                        latest_known_at=dt.date(2025, 3, 10),
                    )
                ]

            return fake

        monkeypatch.setattr(facts, "load", make("facts"))
        monkeypatch.setattr(prices, "load", make("prices"))
        monkeypatch.setattr(macro, "load", make("macro"))
        return calls

    def test_loads_all_sources_when_no_source_flag_is_set(
        self, runner: CliRunner, config_file: Path, source: Web
    ):
        result = run(runner, config_file, "load", "TEST")

        lines = result.output.strip().splitlines()
        assert result.exit_code == 0, result.output
        assert [line.split()[:2] for line in lines] == [
            ["facts", "TEST"],
            ["prices", "TEST"],
            ["macro", "us10y"],
        ]
        assert "dropped missing=1" in lines[2]

    def test_prints_one_line_per_result_when_loads_return(
        self, runner: CliRunner, config_file: Path, seen: list[tuple[str, Any]]
    ):
        result = run(runner, config_file, "load", "TEST")

        assert result.exit_code == 0, result.output
        assert [source for source, _ in seen] == ["facts", "prices", "macro"]
        assert len(result.output.strip().splitlines()) == 3
        assert "added 3" in result.output
        assert "dropped dupe=2" in result.output

    def test_loads_only_chosen_source_when_flag_is_set(
        self, runner: CliRunner, config_file: Path, seen: list[tuple[str, Any]]
    ):
        run(runner, config_file, "load", "TEST", "--prices", "--max-age-days", "2")

        assert [source for source, _ in seen] == ["prices"]
        assert seen[0][1]["max_age"] == dt.timedelta(days=2)

    def test_reads_bulk_archive_through_store_even_when_server_runs(
        self,
        runner: CliRunner,
        config_file: Path,
        seen: list[tuple[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ):
        monkeypatch.setattr(cli, "get_client", lambda config: pytest.fail("must not call the API"))
        archive = tmp_path / "bulk.zip"
        archive.write_bytes(b"")

        result = run(runner, config_file, "load", "TEST", "--facts", "--bulk", str(archive))

        assert result.exit_code == 0, result.output
        assert seen[0][1]["bulk"] == archive

    def test_exits_2_when_bulk_file_does_not_exist(
        self, runner: CliRunner, config_file: Path, seen: list[tuple[str, Any]], tmp_path: Path
    ):
        result = run(runner, config_file, "load", "--facts", "--bulk", str(tmp_path / "none.zip"))

        assert result.exit_code == 2
        assert seen == []

    def test_exits_1_with_one_line_when_bulk_file_is_not_a_zip(
        self, runner: CliRunner, config_file: Path, source: Web, tmp_path: Path
    ):
        archive = tmp_path / "bulk.zip"
        archive.write_bytes(b"not a zip")

        result = run(runner, config_file, "load", "TEST", "--facts", "--bulk", str(archive))

        assert result.exit_code == 1
        assert len(result.output.strip().splitlines()) == 1
        assert "zip" in result.output

    def test_adds_universe_tickers_when_universe_flag_is_set(
        self, runner: CliRunner, config_file: Path, source: Web, seen: list[tuple[str, Any]]
    ):
        run(runner, config_file, "load", "TEST", "--facts", "--universe")

        assert seen[0][1]["tickers"] == ["TEST", "OTHER", "TEST", "TESTB"]
        assert companies.SEC_TICKERS_URL in source.list_urls()

    def test_adds_changed_universe_tickers_when_universe_file_changes_on_the_same_day(
        self,
        runner: CliRunner,
        config_file: Path,
        source: Web,
        universe: Path,
        seen: list[tuple[str, Any]],
    ):
        run(runner, config_file, "load", "--facts", "--universe")
        universe.write_text("ticker,sector\nTEST,Energy\n", encoding="utf-8")

        run(runner, config_file, "load", "--facts", "--universe")

        assert [call["tickers"] for _, call in seen] == [["OTHER", "TEST", "TESTB"], ["TEST"]]
        assert source.list_urls().count(companies.SEC_TICKERS_URL) == 1

    def test_exits_1_after_printing_every_result_when_first_ticker_fails(
        self, runner: CliRunner, config_file: Path, source: Web
    ):
        result = run(runner, config_file, "load", "OTHER", "TEST", "--facts")

        lines = result.output.strip().splitlines()
        assert result.exit_code == 1
        assert [line.split()[:2] for line in lines] == [["facts", "OTHER"], ["facts", "TEST"]]
        assert "warnings error:not_found" in lines[0]
        assert "error:" not in lines[1]

    def test_exits_1_when_api_returns_an_error_result(
        self, runner: CliRunner, config_file: Path, source: Web, monkeypatch: pytest.MonkeyPatch
    ):
        api = TestClient(serve.create_app(load_config(config_file)))
        monkeypatch.setattr(cli, "get_client", lambda config: api)

        result = run(runner, config_file, "load", "OTHER", "TEST", "--facts")

        assert result.exit_code == 1
        assert len(result.output.strip().splitlines()) == 2

    def test_exits_1_with_one_line_when_store_is_in_use(
        self, runner: CliRunner, config_file: Path, locked_store
    ):
        result = run(runner, config_file, "load", "TEST", "--facts")

        [line] = result.output.strip().splitlines()
        assert result.exit_code == 1
        assert line.startswith("the store is in use by another tc process")
        assert "Could not set lock on file" in line

    def test_loads_through_api_when_server_runs(
        self, runner: CliRunner, config_file: Path, source: Web, monkeypatch: pytest.MonkeyPatch
    ):
        api = TestClient(serve.create_app(load_config(config_file)))
        monkeypatch.setattr(cli, "get_client", lambda config: api)

        result = run(runner, config_file, "load", "TEST", "--facts")

        assert result.exit_code == 0, result.output
        assert result.output.startswith("facts  TEST  skipped false")
        assert get_facts_url(CIK) in source.list_urls()

    def test_exits_1_with_one_line_when_source_answers_404(
        self, runner: CliRunner, config_file: Path
    ):
        result = run(runner, config_file, "load", "TEST", "--facts")

        assert result.exit_code == 1
        assert len(result.output.strip().splitlines()) == 1
        assert "warnings error:not_found" in result.output

    def test_exits_1_naming_variable_when_fred_key_is_unset(
        self, runner: CliRunner, config_file: Path, source: Web, monkeypatch: pytest.MonkeyPatch
    ):
        name = load_config(config_file).fred.api_key_env
        monkeypatch.delenv(name)

        result = run(runner, config_file, "load", "--macro")

        assert result.exit_code == 1
        assert name in result.output

    @pytest.mark.parametrize("body", [b"<html>", b"", b"\xff", b"[]", b'{"items": 1}'])
    def test_exits_1_with_one_line_when_api_answer_is_not_a_load_page(
        self, runner: CliRunner, config_file: Path, monkeypatch: pytest.MonkeyPatch, body: bytes
    ):
        api = make_api(lambda request: httpx.Response(200, content=body))
        monkeypatch.setattr(cli, "get_client", lambda config: api)

        result = run(runner, config_file, "load", "TEST", "--facts")

        [line] = result.output.strip().splitlines()
        assert result.exit_code == 1
        assert line.startswith("The API answer to POST /load is not a valid LoadPage")
        assert api.is_closed


class TestLoadThroughApi:
    def test_raises_json_detail_when_body_is_json(self):
        api = make_api(lambda request: httpx.Response(500, json={"detail": "config is wrong"}))

        with pytest.raises(cli_facts.LoadFailed, match=r"^config is wrong$"):
            cli_facts.load_through_api(api, ["TEST"], ["facts"], None)

    def test_joins_the_lines_of_a_detail(self):
        api = make_api(
            lambda request: httpx.Response(503, json={"detail": "in use\r\n\n by  42\n"})
        )

        with pytest.raises(cli_facts.LoadFailed) as caught:
            cli_facts.load_through_api(api, ["TEST"], ["facts"], None)

        assert str(caught.value) == "in use by 42"

    @pytest.mark.parametrize(
        ("response", "status"),
        [
            (httpx.Response(502, text="<html>Bad Gateway</html>"), "502 Bad Gateway"),
            (httpx.Response(503), "503 Service Unavailable"),
            (httpx.Response(599), "599"),
            (httpx.Response(500, json={"detail": " \n"}), "500 Internal Server Error"),
            (httpx.Response(500, json=["detail"]), "500 Internal Server Error"),
        ],
        ids=["html", "empty_body", "status_without_phrase", "blank_detail", "json_list"],
    )
    def test_names_call_and_status_when_response_has_no_detail(
        self, response: httpx.Response, status: str
    ):
        api = make_api(lambda request: response)

        with pytest.raises(cli_facts.LoadFailed) as caught:
            cli_facts.load_through_api(api, ["TEST"], ["facts"], None)

        assert str(caught.value) == (
            f"The API call POST /load failed with HTTP {status}, "
            "so read the output of tc serve and try again."
        )

    def test_joins_the_lines_of_a_transport_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadError("reset\nby peer")

        with pytest.raises(cli_facts.LoadFailed, match=r"^The API call failed: reset by peer$"):
            cli_facts.load_through_api(make_api(handler), ["TEST"], ["facts"], None)

    def test_names_error_type_when_transport_error_has_no_message(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.RemoteProtocolError("")

        with pytest.raises(cli_facts.LoadFailed, match="RemoteProtocolError"):
            cli_facts.load_through_api(make_api(handler), ["TEST"], ["facts"], None)

    def test_posts_without_read_timeout_when_loading(self):
        timeouts: list[dict[str, float | None]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            timeouts.append(request.extensions["timeout"])
            return httpx.Response(200, json={"items": []})

        cli_facts.load_through_api(make_api(handler), ["TEST"], ["facts"], None)

        assert timeouts[0]["read"] is None


@pytest.mark.parametrize(
    "args", [("facts", "TEST"), ("prices", "TEST"), ("macro", "us10y"), ("coverage", "TEST")]
)
def test_read_command_exits_1_with_one_line_when_store_is_in_use(
    runner: CliRunner, config_file: Path, locked_store, args: tuple[str, ...]
):
    result = run(runner, config_file, *args)

    [line] = result.output.strip().splitlines()
    assert result.exit_code == 1
    assert line.startswith("the store is in use by another tc process")
    assert "Could not set lock on file" in line


def test_read_command_names_the_fault_when_store_file_is_corrupt(
    runner: CliRunner, config_file: Path
):
    load_config(config_file).store_path.write_bytes(b"garbage" * 2000)

    result = run(runner, config_file, "macro", "us10y")

    assert result.exit_code == 1
    assert "not a valid DuckDB database file" in result.output


class TestPricesCommand:
    def test_prints_last_bars_and_splits_when_ticker_is_loaded(
        self, runner: CliRunner, config_file: Path, stocked: duckdb.DuckDBPyConnection
    ):
        result = run(runner, config_file, "prices", "TEST")

        split_table = result.output.split("Splits")[1]
        assert result.exit_code == 0, result.output
        assert "2024-06-14" in result.output
        assert "2024-06-10" in split_table
        assert "2024-06-03" not in split_table

    def test_exits_1_when_ticker_has_no_prices(
        self, runner: CliRunner, config_file: Path, stocked: duckdb.DuckDBPyConnection
    ):
        result = run(runner, config_file, "prices", "OTHER")

        assert result.exit_code == 1
        assert "OTHER" in result.output


class TestMacroCommand:
    def test_prints_last_values_when_series_is_loaded(
        self, runner: CliRunner, config_file: Path, stocked: duckdb.DuckDBPyConnection
    ):
        result = run(runner, config_file, "macro", "us10y")

        assert result.exit_code == 0, result.output
        assert "2024-06-06" in result.output
        assert "0.0441" in result.output

    def test_exits_1_with_message_when_name_looks_like_markup(
        self, runner: CliRunner, config_file: Path
    ):
        result = run(runner, config_file, "macro", "[/red]")

        assert result.exit_code == 1
        assert "[/red]" in result.output

    def test_exits_2_with_message_when_config_path_looks_like_markup(
        self, runner: CliRunner, tmp_path: Path
    ):
        result = run(runner, tmp_path / "[bold].toml", "macro", "us10y")

        assert result.exit_code == 2
        assert "[bold].toml" in result.output


class TestCoverageCommand:
    def test_prints_rows_when_coverage_exists(
        self, runner: CliRunner, config_file: Path, stocked: duckdb.DuckDBPyConnection
    ):
        result = run(runner, config_file, "coverage", "TEST")

        revenue = next(line for line in result.output.splitlines() if " revenue " in line)
        assert result.exit_code == 0
        assert "ok" in revenue

    def test_exits_0_when_ticker_is_unknown(
        self, runner: CliRunner, config_file: Path, stocked: duckdb.DuckDBPyConnection
    ):
        result = run(runner, config_file, "coverage", "ZZZZ")

        assert result.exit_code == 0
        assert "ZZZZ" in result.output

    def test_covers_changed_universe_when_universe_file_changes_on_the_same_day(
        self,
        runner: CliRunner,
        config_file: Path,
        stocked: duckdb.DuckDBPyConnection,
        universe: Path,
    ):
        universe.write_text("ticker,sector\nTEST,Energy\n", encoding="utf-8")

        result = run(runner, config_file, "coverage")

        tickers = {line.split()[1] for line in result.output.splitlines() if " revenue " in line}
        assert result.exit_code == 0, result.output
        assert tickers == {"TEST"}

    def test_exits_0_with_message_when_universe_cannot_be_loaded(
        self, runner: CliRunner, config_file: Path
    ):
        result = run(runner, config_file, "coverage")

        assert result.exit_code == 0
        assert companies.SEC_TICKERS_URL in result.output


class TestOpenapiCommand:
    def test_lists_every_facts_path_when_schema_is_printed(
        self, runner: CliRunner, config_file: Path
    ):
        result = run(runner, config_file, "openapi")

        paths = set(json.loads(result.output)["paths"])
        assert paths >= {
            "/fact-metrics",
            "/companies/{ticker}",
            "/facts/{ticker}",
            "/facts/{ticker}/{metric}",
            "/fact/{fact_id}",
            "/prices/{ticker}",
            "/macro/{name}",
            "/coverage",
            "/load",
        }
