from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings
from bikeops.config import load_params
from bikeops.database.actuals import actual_rows
from bikeops.inference.service import ForecastService
from bikeops.ingestion import load_raw
from pipelines import monitor
from tests.conftest import hourly_rows, write_csv

HOUR = pd.Timedelta(hours=1)
WEATHER = {
    "temperature_c": -5.2,
    "humidity_pct": 37,
    "wind_speed_ms": 2.2,
    "visibility_10m": 2000,
    "dew_point_c": -17.6,
    "solar_radiation_mj_m2": 0,
    "rainfall_mm": 0,
    "snowfall_cm": 0,
}


@pytest.fixture
def df(tmp_path) -> pd.DataFrame:
    """29 days in which demand counts up from 200, one per hour."""
    return load_raw(write_csv(tmp_path / "raw.csv", rows=hourly_rows(24 * 29)))


@pytest.fixture
def client(database_url):
    with TestClient(create_app(ForecastService(), Settings(database_url=database_url))) as c:
        yield c


def save_week(store, df, error: float, weather: dict = WEATHER, hours: int = 168) -> None:
    """The last hours of ``df``: known demand, and forecasts that are off by ``error``."""
    store.save_actuals(actual_rows(df))
    store.save_predictions(
        [
            {
                "prediction_id": f"p{row['time']}",
                "forecast_time": row["time"],
                "horizon_hours": 1,
                "predicted": row["rentals"] + error,
                "lower": 0,
                "upper": 9999,
                "model_name": "bike-demand-1h",
                "model_version": "1",
                "is_holiday": False,
                "weather": weather,
            }
            for row in actual_rows(df)[-hours:]
        ]
    )


def run(store, df, tmp_path):
    return monitor.check_all(store, df, load_params(), out=tmp_path / "drift")


def test_a_check_is_saved_shown_and_replaced(store, client, df, tmp_path):
    assert run(store, df, tmp_path) == []
    assert client.get("/api/v1/drift").json() == {"models": []}

    save_week(store, df, error=3)
    (check,) = run(store, df, tmp_path)
    assert (check.hours, check.scored_hours) == (168, 168)
    assert (check.mae, check.naive_mae) == (3, 24)  # demand rises by 24 a day
    page = (tmp_path / "drift" / "bike-demand-1h-v1.html").read_text(encoding="utf-8")
    assert "temperature_c" in page

    run(store, df, tmp_path)  # the same window again
    (shown,) = client.get("/api/v1/drift").json()["models"]
    assert (shown["mae"], shown["naive_mae"]) == (3, 24)
    assert shown["window_end"] == "2017-12-29T23:00:00+09:00"
    # demand only ever rises here, so the last week is the most unusual one
    assert shown["status"] == "drift"
    assert shown["columns"]["demand"]["drifted"] is True
    assert shown["columns"]["temperature_c"]["drifted"] is False

    store.forget_since(check.window_end)
    assert client.get("/api/v1/drift").json() == {"models": []}


def test_a_useless_model_is_reported(store, df, tmp_path):
    save_week(store, df, error=23)
    (check,) = run(store, df, tmp_path)
    assert check.status == "degraded"
    assert "4% better than repeating yesterday" in monitor.describe(check)
    worse = monitor.describe(replace(check, mae=36))
    assert "50% worse than repeating yesterday" in worse


def test_a_new_model_is_not_judged_too_early(store, client, df, tmp_path):
    save_week(store, df, error=3, hours=50)
    run(store, df, tmp_path)
    (shown,) = client.get("/api/v1/drift").json()["models"]
    assert (shown["status"], shown["mae"], shown["columns"]) == ("not_enough_data", None, {})


def test_command(store, df, tmp_path, monkeypatch, database_url, capsys):
    monkeypatch.setattr(monitor, "load_processed", lambda params: df)
    monkeypatch.delenv("BIKEOPS_DATABASE_URL", raising=False)
    assert monitor.main([]) == 1
    monkeypatch.setenv("BIKEOPS_DATABASE_URL", database_url)
    assert monitor.main([]) == 0
    assert "no forecasts" in capsys.readouterr().out
    save_week(store, df, error=3, hours=50)
    assert monitor.main(["--until", "2017-12-29 23:00"]) == 0
    assert "not_enough_data (50 hours)" in capsys.readouterr().out
