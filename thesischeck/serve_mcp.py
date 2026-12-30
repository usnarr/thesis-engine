import duckdb

from thesischeck.config import CardConfig


def build(con: duckdb.DuckDBPyConnection, *, cfg: CardConfig) -> object:
    """Return the MCP server with the read-only card tools."""
    raise NotImplementedError
