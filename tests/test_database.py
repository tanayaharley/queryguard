import sqlite3

from queryguard.database import RESTRICTED, SCHEMA, build_database


def test_same_seed_gives_same_data(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    build_database(a, n_customers=50)
    build_database(b, n_customers=50)
    dumps = [list(sqlite3.connect(p).iterdump()) for p in (a, b)]
    assert dumps[0] == dumps[1]


def test_schema_dictionary_matches_the_database(db):
    conn = sqlite3.connect(db)
    for table, documented in SCHEMA.items():
        actual = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        hidden = {column for t, column in RESTRICTED if t == table}
        assert actual == set(documented) | hidden


def test_data_is_consistent(db):
    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    bad = conn.execute(
        "SELECT COUNT(*) FROM subscriptions WHERE (status = 'canceled') != (end_date IS NOT NULL)"
        " OR end_date < start_date OR (cancel_reason IS NULL) != (status = 'active')"
    ).fetchone()[0]
    assert bad == 0
