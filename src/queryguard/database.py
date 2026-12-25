"""Synthetic SaaS customer database. Fully generated: no real people or companies."""

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any

AS_OF = date(2026, 6, 30)  # the database's "today"
START = date(2023, 1, 1)
SEED = 7

DDL = """
CREATE TABLE plans (
  plan_id INTEGER PRIMARY KEY, name TEXT NOT NULL, monthly_price REAL NOT NULL);
CREATE TABLE customers (
  customer_id INTEGER PRIMARY KEY, company_name TEXT NOT NULL, email TEXT NOT NULL,
  segment TEXT NOT NULL, industry TEXT NOT NULL, country TEXT NOT NULL,
  acquisition_channel TEXT NOT NULL, signup_date TEXT NOT NULL);
CREATE TABLE subscriptions (
  subscription_id INTEGER PRIMARY KEY,
  customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
  plan_id INTEGER NOT NULL REFERENCES plans(plan_id),
  seats INTEGER NOT NULL, start_date TEXT NOT NULL, end_date TEXT,
  status TEXT NOT NULL CHECK (status IN ('active','canceled')), cancel_reason TEXT);
CREATE TABLE invoices (
  invoice_id INTEGER PRIMARY KEY,
  subscription_id INTEGER NOT NULL REFERENCES subscriptions(subscription_id),
  issue_date TEXT NOT NULL, amount REAL NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('paid','overdue','refunded')));
CREATE TABLE support_tickets (
  ticket_id INTEGER PRIMARY KEY,
  customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
  opened_date TEXT NOT NULL, closed_date TEXT, category TEXT NOT NULL,
  priority TEXT NOT NULL, csat INTEGER);
CREATE INDEX idx_sub_customer ON subscriptions(customer_id);
CREATE INDEX idx_inv_sub ON invoices(subscription_id);
CREATE INDEX idx_ticket_customer ON support_tickets(customer_id);
"""

# The data dictionary the agent sees. Columns that are not listed here are not readable.
SCHEMA: dict[str, dict[str, str]] = {
    "plans": {
        "plan_id": "primary key",
        "name": "Basic, Pro or Enterprise",
        "monthly_price": "list price in USD per seat per month",
    },
    "customers": {
        "customer_id": "primary key",
        "company_name": "company name",
        "segment": "Startup, SMB, Mid-Market or Enterprise",
        "industry": "industry name",
        "country": "country name",
        "acquisition_channel": "how the customer found us",
        "signup_date": "YYYY-MM-DD",
    },
    "subscriptions": {
        "subscription_id": "primary key",
        "customer_id": "references customers.customer_id; a customer can have several over time",
        "plan_id": "references plans.plan_id",
        "seats": "number of seats",
        "start_date": "YYYY-MM-DD",
        "end_date": "YYYY-MM-DD, NULL while active",
        "status": "'active' or 'canceled'; canceled means churned",
        "cancel_reason": "reason text, NULL while active",
    },
    "invoices": {
        "invoice_id": "primary key",
        "subscription_id": "references subscriptions.subscription_id",
        "issue_date": "YYYY-MM-DD, first of the month",
        "amount": "USD",
        "status": "'paid', 'overdue' or 'refunded'; revenue counts only 'paid'",
    },
    "support_tickets": {
        "ticket_id": "primary key",
        "customer_id": "references customers.customer_id",
        "opened_date": "YYYY-MM-DD",
        "closed_date": "YYYY-MM-DD, NULL while still open",
        "category": "Billing, Bug, How-to, Integration or Outage",
        "priority": "low, medium, high or urgent",
        "csat": "satisfaction score 1-5, NULL if not rated",
    },
}

# Exists in the database but is never readable through QueryGuard.
RESTRICTED = {("customers", "email")}

DEFINITIONS = [
    f"Today is {AS_OF.isoformat()}. Data starts {START.isoformat()}.",
    "Churn rate (%) = 100.0 * SUM(subscriptions.status = 'canceled') / COUNT(*) over all "
    "subscriptions, active and canceled. 'Churn' alone means churn rate.",
    "MRR (monthly recurring revenue) = SUM(seats * monthly_price) over active subscriptions.",
    "Revenue = SUM(invoices.amount) where invoices.status = 'paid'.",
]

_SEGMENTS = {  # weight, monthly churn hazard, seat range, plan weights
    "Startup": (0.30, 0.040, (1, 12), (0.65, 0.32, 0.03)),
    "SMB": (0.35, 0.028, (3, 30), (0.50, 0.45, 0.05)),
    "Mid-Market": (0.23, 0.016, (20, 120), (0.10, 0.65, 0.25)),
    "Enterprise": (0.12, 0.008, (80, 500), (0.0, 0.25, 0.75)),
}
_COUNTRIES = ["United States", "Canada", "United Kingdom", "Germany", "India", "Australia"]
_INDUSTRIES = ["Healthcare", "Retail", "Finance", "Education", "Manufacturing", "Media"]
_CHANNELS = ["Organic Search", "Paid Ads", "Referral", "Partner", "Outbound Sales"]
_REASONS = ["Price", "Missing features", "Switched to competitor", "Business closed", "Low usage"]
_NAME_A = ["Blue", "North", "Bright", "Iron", "Cedar", "Quantum", "Silver", "Harbor", "Summit"]
_NAME_B = ["field", "wave", "path", "works", "point", "bridge", "leaf", "stone", "grid"]


def _month_starts(first: date, last: date) -> list[date]:
    months, current = [], date(first.year, first.month, 1)
    while current <= last:
        if current >= first:
            months.append(current)
        current = date(current.year + current.month // 12, current.month % 12 + 1, 1)
    return months


def build_database(path: Path, n_customers: int = 1200, seed: int = SEED) -> dict[str, int]:
    """Create the database from scratch and return row counts per table."""
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    prices = {1: 15.0, 2: 39.0, 3: 89.0}
    customers: list[tuple[Any, ...]] = []
    subs: list[tuple[Any, ...]] = []
    invoices: list[tuple[Any, ...]] = []
    tickets: list[tuple[Any, ...]] = []

    for cid in range(1, n_customers + 1):
        segment = rng.choices(list(_SEGMENTS), [s[0] for s in _SEGMENTS.values()])[0]
        _, hazard, seat_range, plan_weights = _SEGMENTS[segment]
        name = f"{rng.choice(_NAME_A)}{rng.choice(_NAME_B)} {cid}"
        signup = START + timedelta(days=rng.randrange((AS_OF - START).days - 30))
        channel = rng.choices(_CHANNELS, [0.30, 0.25, 0.20, 0.10, 0.15])[0]
        customers.append((
            cid, name, f"contact{cid}@example.com", segment, rng.choice(_INDUSTRIES),
            rng.choices(_COUNTRIES, [0.45, 0.12, 0.15, 0.10, 0.11, 0.07])[0],
            channel, signup.isoformat(),
        ))
        if channel == "Paid Ads":
            hazard *= 1.4

        start: date | None = signup
        while start is not None:
            sid, plan = len(subs) + 1, rng.choices([1, 2, 3], plan_weights)[0]
            seats = rng.randint(*seat_range)
            end = None
            for month in _month_starts(start + timedelta(days=30), AS_OF):
                if rng.random() < hazard:
                    end = min(month + timedelta(days=rng.randrange(28)), AS_OF)
                    break
            subs.append((
                sid, cid, plan, seats, start.isoformat(), end and end.isoformat(),
                "canceled" if end else "active",
                rng.choices(_REASONS, [0.32, 0.22, 0.20, 0.08, 0.18])[0] if end else None,
            ))
            for month in _month_starts(start, end or AS_OF):
                status = rng.choices(["paid", "overdue", "refunded"], [0.94, 0.04, 0.02])[0]
                invoices.append((len(invoices) + 1, sid, month.isoformat(),
                                 round(seats * prices[plan], 2), status))
            # A few churned customers come back later.
            back = end + timedelta(days=rng.randint(45, 200)) if end else None
            start = back if back and back < AS_OF and rng.random() < 0.12 else None

        for _ in range(rng.choices(range(7), [30, 22, 17, 12, 9, 6, 4])[0]):
            opened = signup + timedelta(days=rng.randrange((AS_OF - signup).days))
            priority = rng.choices(["low", "medium", "high", "urgent"], [0.35, 0.40, 0.18, 0.07])[0]
            max_days = {"low": 14, "medium": 9, "high": 5, "urgent": 2}[priority]
            closed = opened + timedelta(days=rng.randint(0, max_days))
            is_closed = closed <= AS_OF and rng.random() < 0.95
            category = rng.choices(["Billing", "Bug", "How-to", "Integration", "Outage"],
                                   [0.25, 0.25, 0.28, 0.15, 0.07])[0]
            weights = [15, 20, 30, 25, 10] if category == "Outage" else [5, 8, 17, 35, 35]
            rated = is_closed and rng.random() < 0.6
            csat = rng.choices(range(1, 6), weights)[0] if rated else None
            tickets.append((len(tickets) + 1, cid, opened.isoformat(),
                            closed.isoformat() if is_closed else None, category, priority, csat))

    rows: dict[str, list[tuple[Any, ...]]] = {
        "plans": [(1, "Basic", 15.0), (2, "Pro", 39.0), (3, "Enterprise", 89.0)],
        "customers": customers, "subscriptions": subs,
        "invoices": invoices, "support_tickets": tickets,
    }
    conn = sqlite3.connect(path)
    try:
        conn.executescript(DDL)
        for table, data in rows.items():
            marks = ",".join("?" * len(data[0]))
            conn.executemany(f"INSERT INTO {table} VALUES ({marks})", data)
        conn.commit()
    finally:
        conn.close()
    return {table: len(data) for table, data in rows.items()}
