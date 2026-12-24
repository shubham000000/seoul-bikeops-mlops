import json
import logging
from dataclasses import replace

import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.observability import JsonFormatter
from api.schemas import EXAMPLE_WEATHER
from api.settings import Settings
from bikeops.config import load_params
from bikeops.features import TARGET, FeatureConfig
from bikeops.inference.champions import Champion, export, load_champion, load_exported
from bikeops.inference.history import History
from bikeops.inference.service import ForecastService
from bikeops.ingestion import load_raw
from bikeops.registry.registry import Registry
from tests.conftest import hourly_rows, write_csv
from tests.registry_fixtures import NAME

ADMIN = {"Authorization": "Bearer s3cret"}


class Echo:
    """Forecasts exactly the demand at its shortest lag, so results can be checked by hand."""

    def __init__(self, lag: str):
        self.lag = lag

    def predict(self, x):
        y = x[self.lag].reset_index(drop=True)
        return pd.DataFrame({"forecast": y, "low": y * 0.8, "high": y * 1.3})


def champion(horizon: int, version: str = "1") -> Champion:
    return Champion(
        name=f"bike-demand-{horizon}h",
        version=version,
        run_id="run",
        config=FeatureConfig.from_params(load_params(), horizon),
        model=Echo(f"lag_{horizon}h"),
        git_commit="abc",
        trained_until="2018-10-05 23:00:00",
        promoted_at=None,
        test_scores={"mae": 72.38, "interval_coverage": 0.95},
    )


@pytest.fixture
def df(tmp_path) -> pd.DataFrame:
    """20 days in which demand counts up from 200, one per hour."""
    return load_raw(write_csv(tmp_path / "raw.csv", rows=hourly_rows(24 * 20)))


@pytest.fixture
def app(df):
    service = ForecastService(History(df), {1: champion(1), 24: champion(24)})
    return create_app(service, Settings(admin_token="s3cret"))


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


def body(**changes) -> dict:
    return {
        "forecast_time": "2017-12-15T08:00:00+09:00",
        "horizon_hours": 24,
        "weather": EXAMPLE_WEATHER,
        **changes,
    }


def test_predict(client, df):
    known = int(df.loc[df["timestamp"] == "2017-12-14 08:00", TARGET].item())
    r = client.post("/api/v1/predict", json=body())
    assert r.status_code == 200
    out = r.json()
    assert out["predicted_rentals"] == known
    assert out["prediction_interval"] == {"lower": round(known * 0.8), "upper": round(known * 1.3)}
    assert out["forecast_time"] == "2017-12-15T08:00:00+09:00"
    assert (out["demand_level"], out["model_version"]) == ("medium", "1")
    assert out["prediction_id"].startswith("pred_") and out["latency_ms"] > 0


def test_time_zones_are_converted_and_a_missing_one_means_seoul(client):
    times = ["2017-12-15T08:00:00+09:00", "2017-12-14T23:00:00Z", "2017-12-15T08:00:00"]
    answers = [client.post("/api/v1/predict", json=body(forecast_time=t)).json() for t in times]
    assert {a["forecast_time"] for a in answers} == {times[0]}
    assert len({a["predicted_rentals"] for a in answers}) == 1


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"forecast_time": "2017-12-15T08:30:00+09:00"}, "forecast_time"),
        ({"horizon_hours": 5}, "horizon_hours"),
        ({"weather": {**EXAMPLE_WEATHER, "humidity_pct": 130}}, "weather.humidity_pct"),
        ({"weather": {"temperature_c": 5}}, "weather.humidity_pct"),
        ({"weather": {**EXAMPLE_WEATHER, "moon": 1}}, "weather.moon"),
        ({"is_holliday": True}, "is_holliday"),
    ],
)
def test_invalid_requests_name_the_field(client, changes, field):
    r = client.post("/api/v1/predict", json=body(**changes))
    error = r.json()["error"]
    assert (r.status_code, error["code"]) == (422, "invalid_request")
    assert field in [d["field"] for d in error["details"]]
    assert error["request_id"] == r.headers["X-Request-ID"]


def test_a_time_without_history_is_refused(client):
    r = client.post("/api/v1/predict", json=body(forecast_time="2030-01-01T00:00:00+09:00"))
    assert (r.status_code, r.json()["error"]["code"]) == (422, "no_history")
    assert "available from" in r.json()["error"]["message"]


def test_batch_keeps_the_order_across_models(client):
    items = [body(horizon_hours=h) for h in (24, 1, 24, 1)]
    out = client.post("/api/v1/predict/batch", json={"requests": items}).json()["predictions"]
    assert [p["horizon_hours"] for p in out] == [24, 1, 24, 1]
    single = [client.post("/api/v1/predict", json=i).json()["predicted_rentals"] for i in items]
    assert [p["predicted_rentals"] for p in out] == single


@pytest.mark.parametrize("size", [0, 101])
def test_batch_size_is_limited(client, size):
    r = client.post("/api/v1/predict/batch", json={"requests": [body()] * size})
    assert r.status_code == 422


def test_next_day_uses_only_demand_known_at_the_start(client, df):
    out = client.get("/api/v1/forecast", params={"made_at": "2017-12-15T08:00:00"}).json()
    hours = out["predictions"]
    assert out["weather_source"] == "recorded"
    assert [p["horizon_hours"] for p in hours] == [1] + [24] * 23
    assert hours[0]["forecast_time"] == "2017-12-15T09:00:00+09:00"
    assert hours[-1]["forecast_time"] == "2017-12-16T08:00:00+09:00"
    now = int(df.loc[df["timestamp"] == "2017-12-15 08:00", TARGET].item())
    assert max(p["predicted_rentals"] for p in hours) == now  # demand only ever rises
    assert client.get("/api/v1/forecast").status_code == 200


def test_model_metadata(client):
    models = client.get("/api/v1/model").json()["models"]
    assert [m["horizon_hours"] for m in models] == [1, 24]
    assert models[0]["test_mae"] == 72.4


def test_not_ready_without_models(df):
    with TestClient(create_app(ForecastService(History(df)), Settings())) as client:
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")
        assert (ready.status_code, ready.json()["error"]["code"]) == (503, "not_ready")
        assert client.post("/api/v1/predict", json=body()).status_code == 503
        assert client.get("/api/v1/model").status_code == 503


def test_starts_without_any_champion_and_says_why(train):
    with TestClient(create_app(settings=Settings())) as client:
        assert client.get("/health/live").status_code == 200
        assert "models are not loaded" in client.get("/health/ready").json()["error"]["message"]


def test_reload_needs_the_token(client, app):
    app.state.load_models = lambda service: service.champions.update({1: champion(1, "2")})
    assert client.post("/api/v1/model/reload").status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert client.post("/api/v1/model/reload", headers=wrong).status_code == 401
    assert client.get("/api/v1/model").json()["models"][0]["version"] == "1"
    assert client.post("/api/v1/model/reload", headers=ADMIN).json()["models"][0]["version"] == "2"


def test_reload_is_off_without_a_configured_token(df, monkeypatch):
    monkeypatch.setenv("BIKEOPS_ADMIN_TOKEN", "")
    with TestClient(create_app(ForecastService(History(df)))) as client:
        r = client.post("/api/v1/model/reload", headers={"Authorization": "Bearer x"})
        assert r.status_code == 403


def test_a_failed_reload_keeps_the_old_models(client, app):
    def broken(service):
        raise OSError("artifact is gone")

    app.state.load_models = broken
    r = client.post("/api/v1/model/reload", headers=ADMIN)
    assert r.status_code == 503 and "still serving" in r.json()["error"]["message"]
    assert client.post("/api/v1/predict", json=body()).status_code == 200


def test_unexpected_errors_reveal_nothing(client, app):
    app.state.service.champions = {24: champion(24)}
    app.state.service.champions[24].model.predict = lambda x: 1 / 0
    r = client.post("/api/v1/predict", json=body())
    assert (r.status_code, r.json()["error"]["code"]) == (500, "internal_error")
    assert "division" not in r.text


def test_request_ids_are_kept_only_if_harmless(client):
    given = client.get("/health/live", headers={"X-Request-ID": "abc-123"})
    assert given.headers["X-Request-ID"] == "abc-123"
    unsafe = client.get("/health/live", headers={"X-Request-ID": 'x" injected'})
    assert len(unsafe.headers["X-Request-ID"]) == 32
    assert client.get("/nowhere").json()["error"]["code"] == "not_found"


def test_logs_are_json():
    record = logging.LogRecord("n", logging.INFO, "f", 1, "hello", None, None)
    record.fields = {"status": 200, "value": np.float64(1.5)}
    entry = json.loads(JsonFormatter().format(record))
    assert (entry["message"], entry["status"], entry["value"]) == ("hello", 200, 1.5)


def test_champion_is_loaded_from_the_registry(train):
    run_id = train(100)
    registry = Registry(NAME, load_params()["registry"])
    registry.register_latest()
    registry.promote()
    loaded = load_champion("bike-demand", 24)
    assert (loaded.version, loaded.run_id, loaded.git_commit) == ("1", run_id, "abcdef123")
    assert loaded.config == FeatureConfig.from_params(load_params(), 24)
    out = loaded.predict(pd.DataFrame({"lag_24h": [150.0]}))
    assert out["forecast"].item() == pytest.approx(150)


def test_exported_champions_serve_without_the_registry(train, tmp_path, df, monkeypatch):
    train(100)
    registry = Registry(NAME, load_params()["registry"])
    registry.register_latest()
    registry.promote()
    original, folder = load_champion("bike-demand", 24), tmp_path / "with space" / "out"
    export({24: original}, folder)
    export({24: original}, folder)  # again, as after a promotion of only the other model

    mlflow.set_tracking_uri("http://127.0.0.1:1")  # nothing listens there
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:1")
    copy = load_exported(folder)[24]
    assert copy.details() == original.details()
    x = pd.DataFrame({"lag_24h": [150.0]})
    pd.testing.assert_frame_equal(copy.predict(x), original.predict(x))

    with TestClient(create_app(settings=Settings(champions_dir=folder))) as client:
        assert client.get("/api/v1/model").json()["models"][0]["run_id"] == original.run_id


def test_a_broken_copy_does_not_replace_the_exported_champions(train, tmp_path):
    train(100)
    registry = Registry(NAME, load_params()["registry"])
    registry.register_latest()
    registry.promote()
    good = load_champion("bike-demand", 24)
    export({24: good}, tmp_path / "out")
    index = (tmp_path / "out" / "champions.json").read_text()
    broken = tmp_path / "out" / f"{NAME}-other"
    broken.mkdir()
    (broken / "MLmodel").write_text("flavors: {}")
    with pytest.raises(mlflow.MlflowException):
        export({24: replace(good, run_id="other")}, tmp_path / "out")
    assert (tmp_path / "out" / "champions.json").read_text() == index
