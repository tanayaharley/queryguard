"""Read-only SQL execution with independent layers of protection.

1. sqlglot parses the text: one statement, a SELECT, known tables only.
2. SQLite opens the file read-only and an authorizer checks every table, column and function
   the *compiled* query touches. This is the layer that holds if the parser is fooled.
3. Row, time and value-size limits bound what an allowed query can cost.
"""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import sqlglot
from pydantic import BaseModel
from sqlglot import exp

from queryguard.config import MAX_ROWS, MAX_VALUE_BYTES, TIMEOUT_SECONDS
from queryguard.database import RESTRICTED, SCHEMA

ALLOWED_FUNCTIONS = frozenset(
    # aggregates and window functions
    "count sum total avg min max group_concat string_agg row_number rank dense_rank "
    "percent_rank cume_dist ntile lag lead first_value last_value nth_value "
    # scalars
    "abs round ceil ceiling floor sign mod power pow sqrt coalesce ifnull nullif iif if "
    "lower upper length substr substring trim ltrim rtrim replace instr like glob concat "
    "concat_ws printf format date time datetime julianday strftime timediff unixepoch "
    "typeof".split()
)


class Validation(BaseModel):
    ok: bool
    error: str | None = None


class QueryResult(BaseModel):
    ok: bool
    columns: list[str] = []
    rows: list[list[Any]] = []
    truncated: bool = False
    error: str | None = None


def _check_text(sql: str) -> tuple[str | None, frozenset[str]]:
    """Layer 1. Returns the reason for rejection (or None) and the query's own CTE names."""
    none: frozenset[str] = frozenset()
    try:
        statements = [s for s in sqlglot.parse(sql, dialect="sqlite") if s is not None]
    except sqlglot.errors.SqlglotError as exc:
        return f"SQL syntax error: {str(exc).splitlines()[0]}", none
    if len(statements) != 1:
        return f"Exactly one statement is allowed, found {len(statements)}.", none
    statement = statements[0]
    if not isinstance(statement, exp.Query):
        return "Only SELECT queries are allowed.", none
    ctes = frozenset(cte.alias_or_name.lower() for cte in statement.find_all(exp.CTE))
    # The authorizer trusts CTE names, so they must never shadow a system table.
    if any(name.startswith(("sqlite_", "pragma_")) for name in ctes):
        return "CTE names may not start with sqlite_ or pragma_.", none
    for table in statement.find_all(exp.Table):
        name = table.name.lower()
        if name not in SCHEMA and name not in ctes:
            return f"Unknown table '{table.name}'. Available tables: {', '.join(SCHEMA)}.", none
    return None, ctes


@contextmanager
def _guarded_connection(
    db_path: Path, ctes: frozenset[str]
) -> Iterator[tuple[sqlite3.Connection, list[str]]]:
    """Layers 2 and 3. Yields a connection and the list of denials the authorizer recorded."""
    denials: list[str] = []

    def authorize(
        action: int, arg1: str | None, arg2: str | None, _db: str | None, _src: str | None
    ) -> int:
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            table, column = (arg1 or "").lower(), (arg2 or "").lower()
            if (table, column) in RESTRICTED:
                denials.append(f"Column {table}.{column} is restricted personal data.")
            elif table in ctes and table not in SCHEMA:  # a recursive CTE reading itself
                return sqlite3.SQLITE_OK
            elif table not in SCHEMA:
                denials.append(f"Table '{table}' is not readable.")
            elif column and column not in SCHEMA[table]:  # empty for COUNT(*)
                denials.append(f"Column {table}.{column} is not readable.")
            else:
                return sqlite3.SQLITE_OK
        elif action == sqlite3.SQLITE_FUNCTION:
            if (arg2 or "").lower() in ALLOWED_FUNCTIONS:
                return sqlite3.SQLITE_OK
            denials.append(f"Function {arg2}() is not allowed.")
        else:
            denials.append("Only read operations are allowed.")
        return sqlite3.SQLITE_DENY

    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        conn.set_authorizer(authorize)
        deadline = time.monotonic() + TIMEOUT_SECONDS
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        yield conn, denials
    finally:
        conn.close()


def _explain_error(exc: Exception, denials: list[str]) -> str:
    if denials:
        return denials[0]
    if "interrupted" in str(exc):
        return f"Query exceeded the {TIMEOUT_SECONDS:g}-second time limit."
    return f"Database error: {exc}"


def validate_sql(sql: str, db_path: Path) -> Validation:
    """Check a query without running it."""
    error, ctes = _check_text(sql)
    if error:
        return Validation(ok=False, error=error)
    with _guarded_connection(db_path, ctes) as (conn, denials):
        try:
            conn.execute(f"EXPLAIN {sql}").close()  # compiles, so the authorizer sees everything
        except (sqlite3.Error, sqlite3.Warning, ValueError) as exc:
            return Validation(ok=False, error=_explain_error(exc, denials))
    return Validation(ok=True)


def run_query(sql: str, db_path: Path, max_rows: int = MAX_ROWS) -> QueryResult:
    """Validate, then execute. Validation cannot be skipped by the caller."""
    validation = validate_sql(sql, db_path)
    if not validation.ok:
        return QueryResult(ok=False, error=validation.error)
    _, ctes = _check_text(sql)
    with _guarded_connection(db_path, ctes) as (conn, denials):
        try:
            cursor = conn.execute(sql)
            rows = cursor.fetchmany(max_rows + 1)
        except (sqlite3.Error, sqlite3.Warning, ValueError, MemoryError) as exc:
            return QueryResult(ok=False, error=_explain_error(exc, denials))
        return QueryResult(
            ok=True,
            columns=[d[0] for d in cursor.description],
            rows=[[v.hex() if isinstance(v, bytes) else v for v in r] for r in rows[:max_rows]],
            truncated=len(rows) > max_rows,
        )
