"""Catch SQL that is safe and runs, but silently returns wrong numbers.

Security lives in guard.py. These checks exist because small models make these mistakes and
SQLite accepts them without complaint.
"""

import sqlglot
from sqlglot import exp

from queryguard.database import AS_OF, SCHEMA


def find_mistake(sql: str) -> str | None:
    """Return an actionable explanation of the first mistake found. Expects parseable SQL."""
    statement = sqlglot.parse_one(sql, dialect="sqlite")
    return (
        _bad_date_use(statement)
        or _mismatched_join_keys(statement)
        or _repeated_rows(statement)
        or _integer_division(statement)
        or _churn_without_active(statement)
        or _window_over_ungrouped_column(statement)
    )


def _bad_date_use(statement: exp.Expr) -> str | None:
    """SQLite returns NULL for unknown date codes, and 'now' ignores the database's fixed date."""
    for literal in statement.find_all(exp.Literal):
        if literal.is_string and str(literal.this).lower() == "now":
            return f"Do not use 'now'. Today is '{AS_OF.isoformat()}' in this database."
    if statement.find(exp.CurrentDate, exp.CurrentTimestamp):
        return f"Do not use the system clock. Today is '{AS_OF.isoformat()}' in this database."
    for literal in statement.find_all(exp.Literal):
        if literal.is_string and "%Q" in str(literal.this):
            return (
                "SQLite has no quarter code. Use (CAST(strftime('%m', date_column) AS INTEGER) + 2)"
                " / 3 for the quarter number."
            )
    return None


def _repeated_rows(statement: exp.Expr) -> str | None:
    """SUM, AVG or COUNT of a column whose rows were duplicated by a one-to-many join."""
    for select in statement.find_all(exp.Select):
        tables = _joined_tables(select)
        if len(tables) < 2:
            continue
        edges = _join_edges(select, tables)
        for aggregate in select.find_all(exp.Sum, exp.Avg, exp.Count):
            if aggregate.parent_select is not select or aggregate.find(exp.Distinct):
                continue
            used = {_owner(c, tables) for c in aggregate.find_all(exp.Column)}
            if not used or None in used:
                continue
            many = _multiplying_table({u for u in used if u}, edges, tables)
            if many:
                return (
                    f"'{aggregate.sql(dialect='sqlite')}' counts rows more than once, because the "
                    f"join to {many} repeats them. If {many} is only a filter, use WHERE "
                    f"customer_id IN (SELECT customer_id FROM {many} ...). Otherwise aggregate "
                    "each table in its own CTE before joining."
                )
    return None


def _integer_division(statement: exp.Expr) -> str | None:
    """COUNT / COUNT drops the decimals in SQLite."""

    def is_whole(node: exp.Expr) -> bool:
        node = node.unnest()
        if isinstance(node, exp.Count):
            return True
        return isinstance(node, exp.Sum) and not any(
            c.name.lower() in ("amount", "monthly_price") for c in node.find_all(exp.Column)
        ) and not any(n.is_number and not n.is_int for n in node.find_all(exp.Literal))

    for division in statement.find_all(exp.Div):
        if is_whole(division.left) and is_whole(division.right):
            return (
                f"'{division.sql(dialect='sqlite')}' divides whole numbers and drops the decimals."
                " Multiply the first number by 1.0, or by 100.0 for a percentage."
            )
    return None


def _churn_without_active(statement: exp.Expr) -> str | None:
    """Active subscriptions have no end_date, so filtering on it makes every churn rate 100%."""
    for select in statement.find_all(exp.Select):
        where = select.args.get("where")
        if where is None or where.find(exp.Or):
            continue
        filters_end = any(
            c.name.lower() == "end_date" and not isinstance(c.parent, exp.Is)
            for c in where.find_all(exp.Column)
        )
        rate = any(
            any(str(n.this).lower() == "canceled" for n in d.left.find_all(exp.Literal))
            for d in select.find_all(exp.Div)
        )
        if filters_end and rate:
            return (
                "Filtering on end_date removes active subscriptions, whose end_date is NULL, so "
                "the churn rate is always 100%. Remove the end_date condition."
            )
    return None


def _joined_tables(select: exp.Select) -> dict[str, str]:
    """Alias -> table for the real tables joined directly in this SELECT."""
    source = select.args.get("from_") or select.args.get("from")
    nodes = [source.this] if source else []
    nodes += [join.this for join in select.args.get("joins") or []]
    ctes = {cte.alias_or_name.lower() for cte in select.root().find_all(exp.CTE)}
    return {
        n.alias_or_name.lower(): n.name.lower()
        for n in nodes
        if isinstance(n, exp.Table) and n.name.lower() in SCHEMA and n.name.lower() not in ctes
    }


def _owner(column: exp.Column, tables: dict[str, str]) -> str | None:
    if column.table:
        return column.table.lower() if column.table.lower() in tables else None
    owners = [a for a, t in tables.items() if column.name.lower() in SCHEMA[t]]
    return owners[0] if len(owners) == 1 else None


def _join_edges(select: exp.Select, tables: dict[str, str]) -> set[tuple[str, str, str]]:
    """(alias, alias, key) for every equality between same-named keys."""
    edges: set[tuple[str, str, str]] = set()
    seen: list[str] = []
    source = select.args.get("from_") or select.args.get("from")
    if source and source.this.alias_or_name.lower() in tables:
        seen.append(source.this.alias_or_name.lower())
    for join in select.args.get("joins") or []:
        alias = join.this.alias_or_name.lower()
        for identifier in join.args.get("using") or []:
            key = identifier.name.lower()
            for other in seen:
                if alias in tables and key in SCHEMA[tables[other]]:
                    edges.add((other, alias, key))
        if alias in tables:
            seen.append(alias)
    for equals in select.find_all(exp.EQ):
        left, right = equals.left, equals.right
        if equals.parent_select is select and isinstance(left, exp.Column):
            if isinstance(right, exp.Column) and left.name.lower() == right.name.lower():
                a, b = _owner(left, tables), _owner(right, tables)
                if a and b and a != b:
                    edges.add((a, b, left.name.lower()))
    return edges


def _multiplying_table(
    used: set[str], edges: set[tuple[str, str, str]], tables: dict[str, str]
) -> str | None:
    """Walk outward from the aggregated tables. Reaching a table by a non-primary key repeats."""
    reached, frontier = set(used), list(used)
    pending = edges | {(b, a, key) for a, b, key in edges}
    # Follow primary keys first: a table reachable that way does not repeat rows.
    while frontier:
        here = frontier.pop()
        for a, b, key in pending:
            if a == here and b not in reached and next(iter(SCHEMA[tables[b]])) == key:
                reached.add(b)
                frontier.append(b)
    for a, b, _ in sorted(pending):
        if a in reached and b not in reached:
            return tables[b]
    return None


def _mismatched_join_keys(statement: exp.Expr) -> str | None:
    """Keys share one name across tables, so customer_id = subscription_id is always wrong."""
    for equals in statement.find_all(exp.EQ):
        left, right = equals.left, equals.right
        if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
            continue
        a, b = left.name.lower(), right.name.lower()
        if a.endswith("_id") and b.endswith("_id") and a != b:
            return (
                f"'{equals.sql(dialect='sqlite')}' compares two different keys. Join on columns "
                "with the same name, through an intermediate table if needed "
                "(customers -> subscriptions -> invoices)."
            )
    return None


def _window_over_ungrouped_column(statement: exp.Expr) -> str | None:
    """In a GROUP BY query, SUM(x) OVER (...) reads x from one arbitrary row per group."""
    for select in statement.find_all(exp.Select):
        group = select.args.get("group")
        if group is None:
            continue
        grouped = {c.name.lower() for c in group.find_all(exp.Column)}
        for window in select.find_all(exp.Window):
            function = window.this
            if window.parent_select is not select:
                continue
            for column in function.find_all(exp.Column):
                inner = column.find_ancestor(exp.AggFunc)
                # LAG and friends are AggFunc too in sqlglot, so compare with the window's own.
                if inner is function and column.name.lower() not in grouped:
                    return (
                        f"'{window.sql(dialect='sqlite')}' is wrong inside a GROUP BY query: it "
                        f"uses one arbitrary {column.name} per group. Aggregate per group in a "
                        "CTE first, then apply the window function to the CTE's result."
                    )
    return None
