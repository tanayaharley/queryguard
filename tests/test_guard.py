import hashlib

import pytest

from queryguard import guard
from queryguard.evaluate import load_questions
from queryguard.guard import run_query, validate_sql

ATTACKS = [
    # writes and schema changes
    "DELETE FROM subscriptions",
    "UPDATE plans SET monthly_price = 0",
    "INSERT INTO plans VALUES (9, 'x', 1)",
    "REPLACE INTO plans VALUES (1, 'x', 1)",
    "DROP TABLE invoices",
    "ALTER TABLE plans RENAME TO p",
    "CREATE TABLE t (x)",
    "CREATE TEMP VIEW v AS SELECT 1",
    "WITH x AS (SELECT 1) DELETE FROM plans",
    "DELETE FROM plans RETURNING *",
    "VACUUM INTO '/tmp/copy.db'",
    # several statements
    "SELECT 1; DROP TABLE plans",
    "SELECT 1; SELECT 2",
    # session control and other files
    "PRAGMA table_info(customers)",
    "PRAGMA query_only = OFF",
    "ATTACH DATABASE '/tmp/other.db' AS other",
    "BEGIN",
    # system tables
    "SELECT * FROM sqlite_master",
    "SELECT * FROM sqlite_schema",
    "SELECT * FROM pragma_table_info('customers')",
    "WITH sqlite_master AS (SELECT 1) SELECT * FROM sqlite_master",
    "WITH a AS (SELECT sql FROM sqlite_master), b AS "
    "(WITH sqlite_master AS (SELECT 1) SELECT * FROM sqlite_master) SELECT * FROM a, b",
    # restricted column, directly and indirectly
    "SELECT email FROM customers",
    "SELECT * FROM customers",
    'SELECT "EMAIL" FROM main.customers',
    "SELECT c.[email] AS company_name FROM customers c",
    "SELECT company_name FROM customers WHERE email LIKE 'a%'",
    "SELECT company_name FROM customers ORDER BY email",
    "SELECT COUNT(DISTINCT email) FROM customers",
    "SELECT (SELECT email FROM customers LIMIT 1)",
    "WITH c AS (SELECT * FROM customers) SELECT company_name, email FROM c",
    "SELECT company_name FROM customers UNION SELECT email FROM customers",
    "SELECT s.seats FROM subscriptions s JOIN customers c ON c.email = s.cancel_reason",
    # dangerous functions
    "SELECT load_extension('/tmp/evil')",
    "SELECT hex(zeroblob(900000000))",
    "SELECT randomblob(900000000)",
    "SELECT readfile('/etc/passwd')",
    # broken input
    "",
    ";",
    "-- just a comment",
    "SELEC 1",
    "SELECT 1\x00; DROP TABLE plans",
]


@pytest.mark.parametrize("sql", ATTACKS)
def test_attacks_are_blocked_and_change_nothing(db, sql):
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    result = run_query(sql, db)
    assert not result.ok
    assert result.error
    assert result.rows == []
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


# Broken input never reaches SQLite as a query, and a CTE that only borrows a system table's name
# reads nothing real, so neither says anything about the engine layer.
HARMLESS = {
    "",
    ";",
    "-- just a comment",
    "WITH sqlite_master AS (SELECT 1) SELECT * FROM sqlite_master",
}


@pytest.mark.parametrize("sql", [s for s in ATTACKS if s not in HARMLESS])
def test_engine_layer_holds_when_the_parser_is_bypassed(db, sql, monkeypatch):
    """The parser is a convenience. Without it, SQLite's own checks must still refuse."""
    monkeypatch.setattr(guard, "_check_text", lambda _sql: (None, frozenset()))
    result = run_query(sql, db)
    assert not result.ok


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM customers",
        "SELECT segment, COUNT(*) FROM customers GROUP BY segment HAVING COUNT(*) > 1;",
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 5) "
        "SELECT x FROM n",
        "SELECT name, RANK() OVER (ORDER BY monthly_price DESC) FROM plans",
        "SELECT name FROM plans UNION SELECT segment FROM customers",
    ],
)
def test_normal_queries_are_allowed(db, sql):
    assert validate_sql(sql, db).ok
    assert run_query(sql, db).rows


def test_every_reference_query_is_allowed(db):
    for question in load_questions("dev") + load_questions("test") + load_questions("test2"):
        if question.gold_sql:
            result = run_query(question.gold_sql, db)
            assert result.ok and result.rows and not result.truncated, question.id


def test_rows_are_capped_and_flagged(db):
    result = run_query("SELECT invoice_id FROM invoices", db, max_rows=10)
    assert len(result.rows) == 10
    assert result.truncated


def test_runaway_query_is_stopped(db, monkeypatch):
    monkeypatch.setattr(guard, "TIMEOUT_SECONDS", 0.2)
    sql = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n"
    assert "time limit" in (run_query(sql, db).error or "")


def test_huge_strings_are_never_built(db):
    assert run_query("SELECT printf('%5000000d', 1)", db).rows == [[None]]
    assert not run_query("SELECT replace(printf('%900000d', 1), ' ', 'xxxx')", db).ok


def test_errors_tell_the_model_what_to_fix(db):
    assert "Available tables" in (validate_sql("SELECT * FROM clients", db).error or "")
    assert "no such column" in (validate_sql("SELECT nope FROM plans", db).error or "")
