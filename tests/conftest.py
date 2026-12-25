import os
import tempfile
from pathlib import Path

# Set before queryguard is imported, so tests never touch data/customers.db.
_DB = Path(tempfile.mkdtemp()) / "test.db"
os.environ["QUERYGUARD_DB"] = str(_DB)

import pytest  # noqa: E402

from queryguard.database import build_database  # noqa: E402


@pytest.fixture(scope="session")
def db() -> Path:
    build_database(_DB)
    return _DB
