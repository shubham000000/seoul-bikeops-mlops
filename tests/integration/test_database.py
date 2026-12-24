"""Run against a real PostgreSQL, because the queries use features SQLite does not have."""

import os
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.exc import IntegrityError, OperationalError

from api.main import create_app
from api.schemas import EXAMPLE_WEATHER
from api.settings import Settings
from bikeops.database.actuals import actual_rows
from bikeops.database.models import Base
from bikeops.database.store import PredictionStore
from bikeops.features import TARGET
from bikeops.inference.history import History
from bikeops.inference.service import ForecastService
from bikeops.ingestion import load_raw
from tests.conftest import ROOT, hourly_rows, write_csv
from tests.integration.test_api import body, champion

NIGHT = datetime(2018, 11, 1, 0, tzinfo=UTC)
NOWHERE = "postgresql+psycopg://nobody:wrong@127.0.0.1:1/none"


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
        c.execute(text("TRUNCATE predictions, actuals"))
    yield s
    s.close()


def prediction(n: int, predicted: float, hour: int = 0, **changes) -> dict:
    return {
        "prediction_id": f"p{n}",
        "created_at": NIGHT + timedelta(minutes=n),
        "request_id": "r",
        "forecast_time": NIGHT + timedelta(hours=hour),
        "horizon_hours": 24,
        "predicted": predicted,
        "lower": predicted - 50,
        "upper": predicted + 50,
        "model_name": "bike-demand-24h",
        "model_version": "1",
        "is_holiday": False,
        "weather": EXAMPLE_WEATHER,
        **changes,
    }


def actual(hour: int, rentals: int, is_open: bool = True) -> dict:
    time = NIGHT + timedelta(hours=hour)
    return {"time": time, "rentals": rentals, "is_functioning_day": is_open}


def test_migrations_match_the_models_and_can_be_undone(database_url):
    engine = create_engine(database_url)
    with engine.connect() as c:
        context = MigrationContext.configure(c, opts={"compare_server_default": True})
        assert compare_metadata(context, Base.metadata) == []
    command.downgrade(alembic_config(database_url), "base")
    command.upgrade(alembic_config(database_url), "head")
    engine.dispose()


def test_performance_by_hand(store):
    store.save_predictions(
        [
            prediction(1, 100, hour=0),  # replaced by the later forecast for the same hour
            prediction(2, 210, hour=0),
            prediction(3, 300, hour=1),
            prediction(4, 500, hour=2),  # closed
            prediction(5, 500, hour=3),  # actual not known yet
            prediction(6, 190, hour=0, model_version="2"),
        ]
    )
    store.save_actuals([actual(0, 200), actual(1, 400), actual(2, 0, is_open=False)])
    one, two = store.performance()
    assert (one.model_version, one.hours, one.mae, one.bias) == ("1", 2, 55, -45)
    assert one.interval_coverage == 0.5  # 200 is inside 160-260, 400 is outside 250-350
    assert (two.model_version, two.hours, two.mae) == ("2", 1, 10)
    (later,) = store.performance(since=NIGHT + timedelta(hours=1))
    assert (later.hours, later.mae) == (1, 100)


def test_saving_twice_changes_nothing_and_actuals_can_be_corrected(store):
    for _ in range(2):
        store.save_predictions([prediction(1, 100)])
        store.save_actuals([actual(0, 90)])
    store.save_actuals([actual(0, 95)])
    ((row, rentals),) = store.recent(10)
    assert (row.prediction_id, rentals) == ("p1", 95)


def test_impossible_rows_are_refused_as_a_whole(store):
    with pytest.raises(IntegrityError, match="interval_order"):
        store.save_predictions([prediction(1, 100), prediction(2, 100, lower=150)])
    with pytest.raises(IntegrityError, match="rentals_not_negative"):
        store.save_actuals([actual(0, -1)])
    assert store.recent(10) == []


def test_connections_survive_a_database_restart(store):
    store.ping()
    admin = create_engine(store.engine.url)
    with admin.connect() as c:  # what a restart does to open connections
        c.execute(
            text(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = current_database() AND pid <> pg_backend_pid()"
            )
        )
    admin.dispose()
    store.save_predictions([prediction(1, 100)])
    assert len(store.recent(1)) == 1


@pytest.fixture
def df(tmp_path) -> pd.DataFrame:
    return load_raw(write_csv(tmp_path / "raw.csv", rows=hourly_rows(24 * 20)))


def client_for(df: pd.DataFrame, url: str | None) -> TestClient:
    service = ForecastService(History(df), {1: champion(1), 24: champion(24)})
    return TestClient(create_app(service, Settings(database_url=url)))


def test_api_forecasts_are_saved_and_scored(store, database_url, df):
    with client_for(df, database_url) as client:
        assert client.get("/health/ready").json() == {"status": "ready", "prediction_log": "ok"}
        one = client.post("/api/v1/predict", json=body(), headers={"X-Request-ID": "abc"}).json()
        batch = {"requests": [body(horizon_hours=1), body()]}
        assert client.post("/api/v1/predict/batch", json=batch).status_code == 200

        saved = client.get("/api/v1/predictions").json()["predictions"]
        assert len(saved) == 3
        first = next(p for p in saved if p["prediction_id"] == one["prediction_id"])
        assert first["forecast_time"] == "2017-12-15T08:00:00+09:00"
        assert first["predicted_rentals"] == one["predicted_rentals"]
        assert first["actual_rentals"] is None
        assert store.recent(3)[-1][0].request_id == "abc"
        assert client.get("/api/v1/performance").json() == {"models": []}

        store.save_actuals(actual_rows(df))
        scores = client.get("/api/v1/performance").json()["models"]
        # demand rises by one per hour and the stand-in model repeats the last known hour
        assert [(m["model_name"], m["hours"], m["mae"]) for m in scores] == [
            ("bike-demand-1h", 1, 1.0),
            ("bike-demand-24h", 1, 24.0),
        ]
        assert client.get("/api/v1/predictions", params={"limit": 0}).status_code == 422


def test_actual_rows_are_in_seoul_time(df):
    row = actual_rows(df)[8]
    assert row["time"] == datetime(2017, 11, 30, 23, tzinfo=UTC)  # 1 December, 08:00 in Seoul
    assert row["rentals"] == df[TARGET][8]


def test_forecasts_continue_without_the_database(df, capsys):
    with client_for(df, NOWHERE) as client:
        assert client.get("/health/ready").json()["prediction_log"] == "unavailable"
        out = client.post("/api/v1/predict", json=body())
        assert out.status_code == 200
        r = client.get("/api/v1/performance")
        assert (r.status_code, r.json()["error"]["code"]) == (503, "database_unavailable")
    logged = capsys.readouterr().err
    assert "predictions not saved" in logged and out.json()["prediction_id"] in logged
    assert "wrong" not in logged  # the password


def test_forecasts_work_with_saving_switched_off(df):
    with client_for(df, None) as client:
        assert client.get("/health/ready").json()["prediction_log"] == "off"
        assert client.post("/api/v1/predict", json=body()).status_code == 200
        assert client.get("/api/v1/predictions").status_code == 503


def test_store_reports_an_unreachable_database():
    with pytest.raises(OperationalError):
        PredictionStore.connect(NOWHERE).ping()
