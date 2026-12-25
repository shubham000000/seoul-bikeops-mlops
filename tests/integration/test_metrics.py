import json
import re

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy.exc import OperationalError

from api.main import create_app
from api.settings import Settings
from bikeops.inference.history import History
from bikeops.inference.service import ForecastService
from bikeops.ingestion import load_raw
from bikeops.monitoring.drift import Check
from tests.conftest import ROOT, hourly_rows, write_csv
from tests.integration.test_api import champion

REQUEST = {
    "forecast_time": "2017-12-15T18:00:00+09:00",
    "horizon_hours": 24,
    "weather": {
        "temperature_c": 6.5,
        "humidity_pct": 45,
        "wind_speed_ms": 1.4,
        "visibility_10m": 1800,
        "dew_point_c": -4.6,
        "solar_radiation_mj_m2": 0,
        "rainfall_mm": 0,
        "snowfall_cm": 0,
    },
}
NOW = pd.Timestamp("2018-10-13 23:00", tz="Asia/Seoul").to_pydatetime()


@pytest.fixture
def service(tmp_path) -> ForecastService:
    df = load_raw(write_csv(tmp_path / "raw.csv", rows=hourly_rows(24 * 20)))
    return ForecastService(History(df), {24: champion(24)})


def read(client) -> dict[tuple, float]:
    """{(name, label values sorted by label name): value}"""
    response = client.get("/metrics")
    assert response.status_code == 200
    return {
        (s.name, *(value for _, value in sorted(s.labels.items()))): s.value
        for family in text_string_to_metric_families(response.text)
        for s in family.samples
    }


def test_requests_and_forecasts_are_counted(service):
    with TestClient(create_app(service, Settings(database_url=None))) as client:
        client.post("/api/v1/predict", json=REQUEST)
        client.post("/api/v1/predict/batch", json={"requests": [REQUEST] * 3})
        client.post("/api/v1/predict", json={})
        found = read(client)
    route = "/api/v1/predict"
    assert found["bikeops_http_requests_total", "POST", route, "200"] == 1
    assert found["bikeops_http_requests_total", "POST", route, "422"] == 1
    assert found["bikeops_http_request_seconds_count", "POST", route] == 2
    assert found["bikeops_forecasts_total", "bike-demand-24h", "1"] == 4
    assert found["bikeops_model_info", "bike-demand-24h", "1"] == 1
    assert found["bikeops_ready",] == 1
    assert ("bikeops_database_up",) not in found  # none is configured


def test_made_up_paths_and_methods_do_not_create_new_series(service):
    with TestClient(create_app(service, Settings(database_url=None))) as client:
        for i in range(5):
            client.get(f"/no/such/page/{i}")
            client.request(f"MADEUP{i}", f"/{i}")
        found = read(client)
    unknown = {k: v for k, v in found.items() if k[0] == "bikeops_http_requests_total"}
    assert unknown == {("bikeops_http_requests_total", "other", "unknown", "404"): 10}


def test_unexpected_errors_are_counted(service, monkeypatch):
    def broken(queries):
        raise RuntimeError("bug")

    monkeypatch.setattr(service, "forecast", broken)
    with TestClient(create_app(service, Settings(database_url=None))) as client:
        assert client.post("/api/v1/predict", json=REQUEST).status_code == 500
        assert read(client)["bikeops_http_requests_total", "POST", "/api/v1/predict", "500"] == 1


def test_metrics_continue_without_models_and_database():
    nowhere = "postgresql+psycopg://x:x@127.0.0.1:1/x"
    with TestClient(create_app(ForecastService(), Settings(database_url=nowhere))) as client:
        found = read(client)
    assert (found["bikeops_ready",], found["bikeops_database_up",]) == (0, 0)


def test_lost_forecasts_are_counted(service):
    nowhere = "postgresql+psycopg://x:x@127.0.0.1:1/x"
    with TestClient(create_app(service, Settings(database_url=nowhere))) as client:
        assert read(client)["bikeops_forecasts_not_saved_total",] == 0
        client.post("/api/v1/predict/batch", json={"requests": [REQUEST] * 3})
        assert read(client)["bikeops_forecasts_not_saved_total",] == 3


@pytest.fixture
def checked(service, store, database_url):
    drifted = {"distance": 2.0, "limit": 1.0, "drifted": True}
    columns = {"x": drifted, "y": {**drifted, "drifted": False}}
    store.save_checks(
        [
            Check(NOW, NOW, "a", "1", "degraded", 168, columns, 168, 160.0, 150.0),
            Check(NOW, NOW, "b", "2", "not_enough_data", 5),
        ]
    )
    with TestClient(create_app(service, Settings(database_url=database_url))) as client:
        client.post("/api/v1/predict", json=REQUEST)
        yield read(client)


def test_the_newest_model_check_is_shown(checked):
    assert checked["bikeops_check_mae", "a", "1"] == 160
    assert checked["bikeops_check_naive_mae", "a", "1"] == 150
    assert checked["bikeops_check_drifted_columns", "a", "1"] == 1
    assert ("bikeops_check_mae", "b", "2") not in checked  # unknown is not zero
    active = {k[1:] for k, v in checked.items() if k[0] == "bikeops_check_status" and v == 1}
    assert active == {("a", "1", "degraded"), ("b", "2", "not_enough_data")}


def test_the_last_known_check_survives_a_database_outage(service, store, database_url, monkeypatch):
    store.save_checks([Check(NOW, NOW, "a", "1", "degraded", 168, {}, 168, 160.0, 150.0)])
    app = create_app(service, Settings(database_url=database_url))
    with TestClient(app) as client:
        assert read(client)["bikeops_database_up",] == 1

        def down():
            raise OperationalError("select", {}, Exception())

        monkeypatch.setattr(app.state.store, "latest_checks", down)
        found = read(client)
        assert found["bikeops_database_up",] == 0
        assert found["bikeops_check_status", "a", "1", "degraded"] == 1


def test_dashboard_and_alerts_only_use_metrics_that_exist(checked):
    dashboard = json.loads((ROOT / "monitoring/grafana/dashboards/bikeops.json").read_text())
    rules = yaml.safe_load((ROOT / "monitoring/prometheus/alerts.yml").read_text())
    queries = [t["expr"] for p in dashboard["panels"] for t in p.get("targets", [])]
    queries += [r["expr"] for g in rules["groups"] for r in g["rules"]]
    used = set(re.findall(r"\b(?:bikeops|process)_\w+", " ".join(queries)))
    names = {key[0] for key in checked}
    # only Linux offers process_*, and the containers run Linux
    assert len(used) > 8 and {n for n in used if n.startswith("bikeops_")} <= names
