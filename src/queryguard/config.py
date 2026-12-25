"""Settings, overridable with QUERYGUARD_* environment variables."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.environ.get("QUERYGUARD_DB", PROJECT_ROOT / "data" / "customers.db"))
MODEL = os.environ.get("QUERYGUARD_MODEL", "qwen2.5:7b-instruct")

MAX_ROWS = 200  # rows returned to the caller
TIMEOUT_SECONDS = 5.0  # wall-clock budget for one query
MAX_VALUE_BYTES = 1_000_000  # largest single string/blob SQLite may build
MAX_MODEL_CALLS = 8  # planning calls per attempt, before the attempt fails
MAX_ATTEMPTS = 3  # independent attempts; stops early once two agree
VOTE_TEMPERATURE = 0.6  # sampling for the second and third attempt
