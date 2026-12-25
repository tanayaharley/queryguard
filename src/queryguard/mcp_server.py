"""MCP server exposing the guarded database over stdio. Works with any MCP client."""

from mcp.server.fastmcp import FastMCP

from queryguard import guard
from queryguard.config import DB_PATH
from queryguard.database import DEFINITIONS, SCHEMA
from queryguard.lint import find_mistake

mcp = FastMCP("queryguard", log_level="WARNING")


@mcp.tool()
def list_tables() -> str:
    """List the tables, their columns and the business definitions."""
    tables = [f"{table}({', '.join(columns)})" for table, columns in SCHEMA.items()]
    return "\n".join(["Tables:", *tables, "", "Definitions:", *DEFINITIONS])


@mcp.tool()
def describe_tables(tables: list[str]) -> str:
    """Get column meanings, allowed values and join keys for one or more tables."""
    parts = []
    for table in tables:
        columns = SCHEMA.get(table.lower())
        if columns is None:
            parts.append(f"Unknown table '{table}'. Available: {', '.join(SCHEMA)}.")
        else:
            parts.append("\n".join([f"{table}:", *(f"  {c}: {d}" for c, d in columns.items())]))
    return "\n".join(parts)


@mcp.tool()
def sample_values(table: str, column: str) -> str:
    """List up to 20 distinct values of a column, to get spelling and format right."""
    table, column = table.lower(), column.lower()
    if column not in SCHEMA.get(table, {}):  # also keeps the f-string below injection-free
        return f"Column {table}.{column} is not available."
    sql = f"SELECT DISTINCT {column} FROM {table} ORDER BY 1 LIMIT 20"
    return ", ".join(str(row[0]) for row in guard.run_query(sql, DB_PATH).rows)


@mcp.tool()
def validate_sql(sql: str) -> guard.Validation:
    """Check that a query is a safe, valid read-only SELECT with sound joins, without running it."""
    check = guard.validate_sql(sql, DB_PATH)
    if check.ok and (mistake := find_mistake(sql)):
        return guard.Validation(ok=False, error=mistake)
    return check


@mcp.tool()
def run_query(sql: str) -> guard.QueryResult:
    """Run one read-only SQLite SELECT query and return its rows."""
    return guard.run_query(sql, DB_PATH)


if __name__ == "__main__":
    mcp.run()
