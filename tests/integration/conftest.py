"""A real PostgreSQL database, created anew for each test session."""

import os

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, make_url, text

from bikeops.database.store import PredictionStore
from tests.conftest import ROOT


@pytest.fixture(scope="session")
def database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set; `make test` sets it when `make db` is running")
    parsed = make_url(url)
    # these tests empty the tables
    assert parsed.database.endswith("_test"), "refusing to run on a database not named *_test"
    server = create_engine(parsed.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with server.connect() as c:
        c.execute(text(f'DROP DATABASE IF EXISTS "{parsed.database}" WITH (FORCE)'))
        c.execute(text(f'CREATE DATABASE "{parsed.database}"'))
    server.dispose()
    command.upgrade(alembic_config(url), "head")
    return url


def alembic_config(url: str) -> Config:
    config = Config(ROOT / "alembic.ini")
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


@pytest.fixture
def store(database_url):
    s = PredictionStore.connect(database_url)
    with s.engine.begin() as c:
        c.execute(text("TRUNCATE predictions, actuals, drift_checks"))
    yield s
    s.close()
