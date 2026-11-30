import os

import psycopg
import pytest

from rag_eval.__main__ import DEFAULT_DATABASE

ADMIN = os.environ.get("RAG_DATABASE_URL", DEFAULT_DATABASE)
TEST_DATABASE = "rag_test"


@pytest.fixture(scope="session")
def database_url():
    """A throwaway database, so tests never touch an index built by a real run."""
    try:
        with psycopg.connect(ADMIN, autocommit=True, connect_timeout=3) as admin:
            admin.execute(f"DROP DATABASE IF EXISTS {TEST_DATABASE} WITH (FORCE)")
            admin.execute(f"CREATE DATABASE {TEST_DATABASE}")
    except psycopg.OperationalError as error:
        if os.environ.get("RAG_REQUIRE_DATABASE"):
            raise
        pytest.skip(f"database not available (start it with `make db`): {error}")
    yield ADMIN.rsplit("/", 1)[0] + "/" + TEST_DATABASE
    with psycopg.connect(ADMIN, autocommit=True) as admin:
        admin.execute(f"DROP DATABASE {TEST_DATABASE} WITH (FORCE)")
