import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal

import duckdb
from pydantic import AfterValidator, BaseModel, BeforeValidator


def as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def parse_json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


UtcDatetime = Annotated[datetime, AfterValidator(as_utc)]
JsonDict = Annotated[dict[str, Any], BeforeValidator(parse_json)]
RunStatus = Literal["running", "done", "failed"]

DDL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR PRIMARY KEY,
    kind VARCHAR NOT NULL,
    thesis_id VARCHAR,
    status VARCHAR NOT NULL,
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    trace_id VARCHAR,
    error VARCHAR
);
CREATE TABLE IF NOT EXISTS llm_calls (
    call_id VARCHAR PRIMARY KEY,
    run_id VARCHAR,
    role VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    prompt_version VARCHAR NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    tokens_cached INTEGER NOT NULL,
    cost_usd DOUBLE NOT NULL,
    cache_hit BOOLEAN NOT NULL,
    duration_ms INTEGER NOT NULL,
    trace_id VARCHAR NOT NULL,
    span_id VARCHAR NOT NULL,
    created_at TIMESTAMP NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_results (
    eval VARCHAR NOT NULL,
    role VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    prompt_version VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    git_commit VARCHAR NOT NULL,
    score DOUBLE NOT NULL,
    n INTEGER NOT NULL,
    metrics JSON NOT NULL,
    created_at TIMESTAMP NOT NULL
);
"""

# Each step moves a store up by one version, and the version of a store is the number of its steps.
# Add a step at the end only. A store never runs a changed step a second time.
# A step must also work when its table is missing.
# A new step needs a hash and a store fixture. See STEP_HASHES in tests/test_migrations.py.
MIGRATIONS: tuple[str, ...] = (
    # `documents.sha256` was unique, and DuckDB cannot drop a constraint. The DDL makes the table
    # again, so the step stops if a row would be lost.
    """
    CREATE TABLE IF NOT EXISTS documents (doc_id VARCHAR);
    SELECT error(
        'Schema step 1 cannot replace the table documents because it holds ' || count(*)
        || ' row(s), so move them to another table and try again.'
    )
    FROM documents HAVING count(*) > 0;
    DROP TABLE documents;
    """,
)


class StoreVersionError(Exception):
    """The store file has no valid schema version, or a higher one than this code."""


class Run(BaseModel):
    run_id: str
    kind: str
    thesis_id: str | None = None
    status: RunStatus
    started_at: UtcDatetime
    finished_at: UtcDatetime | None = None
    trace_id: str | None = None
    error: str | None = None


class LlmCall(BaseModel):
    call_id: str
    run_id: str | None
    role: str
    model: str
    prompt_version: str
    tokens_in: int
    tokens_out: int
    tokens_cached: int
    cost_usd: float
    cache_hit: bool
    duration_ms: int
    trace_id: str
    span_id: str
    created_at: UtcDatetime


class EvalResult(BaseModel):
    eval: str
    role: str
    model: str
    prompt_version: str
    dataset_version: str
    git_commit: str
    score: float
    n: int
    metrics: JsonDict
    created_at: UtcDatetime


class RunSummary(BaseModel):
    run_id: str
    kind: str
    thesis_id: str | None
    status: RunStatus
    started_at: UtcDatetime
    finished_at: UtcDatetime | None
    cost_usd: float
    tokens_in: int
    tokens_out: int
    models: list[str]


class RoleUsage(BaseModel):
    role: str
    model: str
    prompt_version: str
    calls: int
    tokens_in: int
    tokens_out: int
    tokens_cached: int
    cost_usd: float
    cache_hits: int


def list_table_modules() -> tuple[ModuleType, ...]:
    """Return the slice modules whose `DDL` joins the schema. A slice adds one line here."""
    # Slice modules import store, so they load inside this function, not at the top of the file.
    from thesischeck import (
        companies,
        digest,
        facts,
        fetch,
        filings,
        macro,
        passages,
        prices,
        search,
    )

    return (companies, facts, fetch, macro, prices, filings, passages, search, digest)


def ensure_version(con: duckdb.DuckDBPyConnection) -> None:
    """Give a store without a version its first one: 0 if it has tables, else the last version."""
    with transaction(con):
        tables = con.execute("SHOW TABLES").fetchall()
        if ("schema_version",) in tables:
            return
        con.execute("CREATE TABLE schema_version (version INTEGER NOT NULL CHECK (version >= 0))")
        con.execute("INSERT INTO schema_version VALUES (?)", [0 if tables else len(MIGRATIONS)])


def run_next_step(con: duckdb.DuckDBPyConnection) -> bool:
    """Run the first missing step. Return False if the store has the last version."""
    with transaction(con):
        # The read is inside the transaction, so a step that another connection ran is not repeated.
        versions = con.execute("SELECT version FROM schema_version").fetchall()
        if len(versions) != 1:
            raise StoreVersionError(
                f"The store table schema_version has {len(versions)} rows instead of 1, so replace "
                "the store file with an intact copy and try again."
            )
        [(version,)] = versions
        # A version table that an early build made has no CHECK, so the table can hold such a row.
        if version is None or version < 0:
            raise StoreVersionError(
                f"The store table schema_version holds {version} instead of a number of steps, so "
                "replace the store file with an intact copy and try again."
            )
        if version > len(MIGRATIONS):
            raise StoreVersionError(
                f"The store has schema version {version}, but this code supports only version "
                f"{len(MIGRATIONS)}, so update thesischeck and try again."
            )
        if version == len(MIGRATIONS):
            return False
        con.execute(MIGRATIONS[version])
        con.execute("UPDATE schema_version SET version = ?", [version + 1])
    return True


def connect(path: Path) -> duckdb.DuckDBPyConnection:
    """Open the store file, run its missing migration steps, and create the missing tables.

    Raise `StoreVersionError` if the store is newer than this code or has no valid version.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    try:
        ensure_version(con)
        while run_next_step(con):
            pass
        # The DDL can index a column that a step adds, so it runs after the steps.
        for ddl in (DDL, *(module.DDL for module in list_table_modules())):
            con.execute(ddl)
    except BaseException:
        con.close()
        raise
    return con


@contextmanager
def transaction(con: duckdb.DuckDBPyConnection) -> Iterator[None]:
    """Commit the writes of the block, or roll all of them back if the block raises.

    DuckDB has no nested transactions, so the caller must not hold one already.
    """
    con.begin()
    try:
        yield
    except BaseException:
        con.rollback()
        raise
    con.commit()


def naive_utc(value: datetime | None) -> datetime | None:
    return None if value is None else as_utc(value).replace(tzinfo=None)


def insert_run(con: duckdb.DuckDBPyConnection, run: Run) -> None:
    con.execute(
        "INSERT INTO runs (run_id, kind, thesis_id, status, started_at, finished_at, trace_id, "
        "error) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            run.run_id,
            run.kind,
            run.thesis_id,
            run.status,
            naive_utc(run.started_at),
            naive_utc(run.finished_at),
            run.trace_id,
            run.error,
        ],
    )


def finish_run(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    status: RunStatus,
    finished_at: datetime,
    error: str | None = None,
) -> None:
    con.execute(
        "UPDATE runs SET status = ?, finished_at = ?, error = ? WHERE run_id = ?",
        [status, naive_utc(finished_at), error, run_id],
    )


def reopen_run(con: duckdb.DuckDBPyConnection, run_id: str, trace_id: str) -> None:
    con.execute(
        "UPDATE runs SET status = 'running', finished_at = NULL, error = NULL, trace_id = ? "
        "WHERE run_id = ?",
        [trace_id, run_id],
    )


def insert_row(con: duckdb.DuckDBPyConnection, table: str, row: dict[str, Any]) -> None:
    # A record field can be a reserved word, such as `offset`.
    columns = ", ".join(f'"{name}"' for name in row)
    con.execute(
        f"INSERT INTO {table} ({columns}) VALUES ({', '.join('?' * len(row))})",
        list(row.values()),
    )


def insert_llm_call(con: duckdb.DuckDBPyConnection, call: LlmCall) -> None:
    row = call.model_dump()
    row["created_at"] = naive_utc(call.created_at)
    insert_row(con, "llm_calls", row)


def write_eval(con: duckdb.DuckDBPyConnection, result: EvalResult) -> None:
    row = result.model_dump()
    row["metrics"] = json.dumps(result.metrics)
    row["created_at"] = naive_utc(result.created_at)
    insert_row(con, "eval_results", row)


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any]) -> list[dict]:
    cursor = con.execute(sql, params)
    names = [column[0] for column in cursor.description or []]
    return [dict(zip(names, values, strict=True)) for values in cursor.fetchall()]


def get_run(con: duckdb.DuckDBPyConnection, run_id: str) -> Run | None:
    rows = fetch_dicts(con, "SELECT * FROM runs WHERE run_id = ?", [run_id])
    return Run.model_validate(rows[0]) if rows else None


def list_llm_calls(con: duckdb.DuckDBPyConnection, run_id: str) -> list[LlmCall]:
    rows = fetch_dicts(
        con, "SELECT * FROM llm_calls WHERE run_id = ? ORDER BY created_at, rowid", [run_id]
    )
    return [LlmCall.model_validate(row) for row in rows]


RUN_SUMMARY_SQL = """
SELECT r.run_id, r.kind, r.thesis_id, r.status, r.started_at, r.finished_at,
       coalesce(sum(c.cost_usd), 0) AS cost_usd,
       coalesce(sum(c.tokens_in), 0) AS tokens_in,
       coalesce(sum(c.tokens_out), 0) AS tokens_out,
       coalesce(list_sort(list_distinct(list(c.model))), []) AS models
FROM runs r LEFT JOIN llm_calls c ON c.run_id = r.run_id
"""


def list_run_summaries(
    con: duckdb.DuckDBPyConnection, limit: int, offset: int
) -> tuple[list[RunSummary], int]:
    rows = fetch_dicts(
        con,
        RUN_SUMMARY_SQL + " GROUP BY ALL ORDER BY r.started_at DESC, r.run_id LIMIT ? OFFSET ?",
        [limit, offset],
    )
    total_row = con.execute("SELECT count(*) FROM runs").fetchone()
    total = total_row[0] if total_row else 0
    return [RunSummary.model_validate(row) for row in rows], total


def get_run_summary(con: duckdb.DuckDBPyConnection, run_id: str) -> RunSummary | None:
    rows = fetch_dicts(con, RUN_SUMMARY_SQL + " WHERE r.run_id = ? GROUP BY ALL", [run_id])
    return RunSummary.model_validate(rows[0]) if rows else None


def list_role_usage(con: duckdb.DuckDBPyConnection, run_id: str) -> list[RoleUsage]:
    rows = fetch_dicts(
        con,
        """
        SELECT role, model, prompt_version,
               count(*) AS calls,
               sum(tokens_in) AS tokens_in,
               sum(tokens_out) AS tokens_out,
               sum(tokens_cached) AS tokens_cached,
               sum(cost_usd) AS cost_usd,
               count(*) FILTER (WHERE cache_hit) AS cache_hits
        FROM llm_calls WHERE run_id = ?
        GROUP BY role, model, prompt_version
        ORDER BY min(created_at), min(rowid)
        """,
        [run_id],
    )
    return [RoleUsage.model_validate(row) for row in rows]


def list_eval_results(con: duckdb.DuckDBPyConnection) -> list[EvalResult]:
    rows = fetch_dicts(con, "SELECT * FROM eval_results ORDER BY created_at DESC", [])
    return [EvalResult.model_validate(row) for row in rows]
