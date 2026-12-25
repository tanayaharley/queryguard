import pytest

from queryguard.evaluate import load_questions
from queryguard.lint import find_mistake


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1 FROM customers c JOIN invoices i ON c.customer_id = i.subscription_id",
        "SELECT 1 FROM customers c, invoices i WHERE i.subscription_id = c.customer_id",
        "SELECT status, SUM(amount) OVER (ORDER BY status) FROM invoices GROUP BY status",
        "SELECT status, LAG(amount) OVER (ORDER BY status) FROM invoices GROUP BY status",
        # repeated rows
        "SELECT SUM(s.status = 'canceled') FROM subscriptions s "
        "JOIN support_tickets t ON s.customer_id = t.customer_id",
        "SELECT SUM(seats) FROM subscriptions JOIN invoices USING (subscription_id)",
        "SELECT SUM(i.amount) FROM customers c JOIN subscriptions s USING (customer_id) "
        "JOIN invoices i USING (subscription_id) JOIN support_tickets t USING (customer_id)",
        # dates
        "SELECT COUNT(*) FROM invoices WHERE issue_date < date('now')",
        "SELECT COUNT(*) FROM invoices WHERE issue_date < CURRENT_DATE",
        "SELECT strftime('%Y-%Q', issue_date) FROM invoices",
        # lost decimals
        "SELECT COUNT(*) / COUNT(DISTINCT customer_id) FROM support_tickets",
        # active subscriptions dropped from a churn rate
        "SELECT 100.0 * SUM(status = 'canceled') / COUNT(*) FROM subscriptions "
        "WHERE end_date <= '2026-06-30'",
    ],
)
def test_catches_silent_mistakes(sql):
    assert find_mistake(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1 FROM customers c JOIN subscriptions s ON c.customer_id = s.customer_id",
        "SELECT status, SUM(SUM(amount)) OVER (ORDER BY status) FROM invoices GROUP BY status",
        "SELECT status, LAG(SUM(amount)) OVER (ORDER BY status) FROM invoices GROUP BY status",
        "SELECT status, RANK() OVER (ORDER BY SUM(amount)) FROM invoices GROUP BY status",
        "SELECT amount, SUM(amount) OVER (ORDER BY invoice_id) FROM invoices",
        "SELECT SUM(i.amount) FROM customers c JOIN subscriptions s USING (customer_id) "
        "JOIN invoices i USING (subscription_id)",
        "SELECT COUNT(DISTINCT c.customer_id) FROM customers c "
        "JOIN support_tickets t ON c.customer_id = t.customer_id",
        "SELECT SUM(s.seats * p.monthly_price) FROM subscriptions s JOIN plans p USING (plan_id)",
        "SELECT 1.0 * COUNT(*) / COUNT(DISTINCT customer_id) FROM support_tickets",
        "SELECT SUM(amount) / COUNT(*) FROM invoices",
    ],
)
def test_accepts_correct_queries(sql):
    assert find_mistake(sql) is None


def test_no_false_alarms_on_reference_queries():
    for question in load_questions("dev") + load_questions("test") + load_questions("test2"):
        if question.gold_sql:
            assert find_mistake(question.gold_sql) is None, question.id
