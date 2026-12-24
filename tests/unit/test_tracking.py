import subprocess

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.models.utils import _enforce_schema
from sklearn.linear_model import LinearRegression

from bikeops.config import load_params
from bikeops.evaluation.intervals import RelativeInterval
from bikeops.features import TARGET, FeatureConfig, build_features
from bikeops.inference.forecaster import DemandForecaster
from bikeops.ingestion import load_raw
from bikeops.training.tracking import (
    Trial,
    code_version,
    configure,
    file_sha256,
    log_training,
    select_experiment,
)

SCORES = {"mae": 10.0, "rmse": 15.0}


@pytest.fixture
def example() -> pd.DataFrame:
    return pd.DataFrame({"lag_24h": [100.0, 200.0, 300.0], "is_weekend": [1, 0, 0]})


@pytest.fixture
def model(example) -> LinearRegression:
    return LinearRegression().fit(example, np.array([110, 190, 310]))


@pytest.fixture
def tracked(tmp_path, monkeypatch, example, model):
    """One logged training run, in a folder with a space in its name."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    root = tmp_path / "with space"
    root.mkdir()
    before = mlflow.get_tracking_uri()
    params = load_params()
    data_path = root / "bike_demand.csv"
    pd.DataFrame({"hour": [0, 1], TARGET: [5, 6]}).to_csv(data_path, index=False)
    report = {
        "horizon_hours": 24,
        "winner": "ridge",
        "settings": {"alpha": 1.0},
        "best_baseline": "naive_24h",
        "test_mae_improvement": 0.5,
        "validation": {"ridge": SCORES},
        "test": {"ridge": SCORES, "ridge_lagged_weather": SCORES, "naive_24h": {"mae": 20.0}},
    }
    artifact = {
        "model": model,
        "feature_config": FeatureConfig.from_params(params, 24),
        "features": list(example.columns),
        "interval": RelativeInterval(-0.2, 0.3),
        "trained_until": pd.Timestamp("2018-10-05 23:00"),
        "example": example,
    }
    trials = [
        Trial("ridge", "tuning", {"mae": 12.0}, 0.1, {"alpha": 1.0}),
        Trial("naive_24h", "validation", {"mae": 20.0}, 0.0),
    ]
    configure(params, root)
    select_experiment(params, 24, root)
    code = {"git_commit": "abc", "git_dirty": "false"}
    run_id = log_training(report, artifact, trials, params, data_path, code, seconds=1.5)
    yield run_id, data_path
    mlflow.set_tracking_uri(before)


def test_run_can_be_traced_to_code_data_and_settings(tracked):
    run_id, data_path = tracked
    run = mlflow.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert mlflow.get_experiment(run.info.experiment_id).name == "bike-demand-24h"
    assert run.data.tags["git_commit"] == "abc"
    assert run.data.tags["data_sha256"] == file_sha256(data_path)
    assert run.data.params["alpha"] == "1.0"
    assert run.data.metrics["test_mae"] == 10
    assert run.data.metrics["test_mae_best_baseline"] == 20
    assert [i.dataset.name for i in run.inputs.dataset_inputs] == ["bike_demand"]


def test_every_trial_is_a_child_run(tracked):
    run_id, _ = tracked
    runs = mlflow.search_runs(
        experiment_names=["bike-demand-24h"],
        filter_string=f"tags.mlflow.parentRunId = '{run_id}'",
    ).set_index("tags.stage")
    assert len(runs) == 2
    assert runs.loc["tuning", "metrics.cv_mae"] == 12
    assert runs.loc["validation", "params.model"] == "naive_24h"


def test_logged_model_predicts_like_the_original(tracked, model, example):
    loaded = mlflow.pyfunc.load_model(f"runs:/{tracked[0]}/model")
    out = loaded.predict(example)
    assert out["forecast"].to_numpy() == pytest.approx(model.predict(example))
    assert (out["low"] < out["forecast"]).all() and (out["forecast"] < out["high"]).all()
    with pytest.raises(mlflow.MlflowException, match="lag_24h"):
        loaded.predict(example.drop(columns="lag_24h"))


def test_schema_accepts_real_features_with_a_missing_weather_reading(valid_csv):
    config = FeatureConfig.from_params(load_params(), 24)
    x = build_features(load_raw(valid_csv), config)
    signature = mlflow.models.infer_signature(x.tail(5))
    x.loc[x.index[-1], "humidity_pct"] = np.nan
    checked = _enforce_schema(x.tail(5), signature.inputs)
    assert checked["humidity_pct"].isna().sum() == 1


def test_forecasts_are_never_negative(example):
    falling = LinearRegression().fit(example, [-50, -60, -70])
    out = DemandForecaster(falling, RelativeInterval(-0.2, 0.3)).predict(None, example)
    assert (out["forecast"] == 0).all() and (out["low"] == 0).all()


def test_tracking_uri_from_the_environment_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.example:5000")
    before = mlflow.get_tracking_uri()
    configure(load_params(), tmp_path)
    assert mlflow.get_tracking_uri() == before
    assert not list(tmp_path.iterdir())


def test_code_version_reports_uncommitted_changes(tmp_path):
    assert code_version(tmp_path)["git_commit"] == "unknown"

    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("commit", "--allow-empty", "-m", "first")
    version = code_version(tmp_path)
    assert len(version["git_commit"]) == 40 and version["git_dirty"] == "false"
    (tmp_path / "dvc.lock").write_text("x")  # written by the pipeline itself
    assert code_version(tmp_path)["git_dirty"] == "false"
    (tmp_path / "new.txt").write_text("x")
    assert code_version(tmp_path)["git_dirty"] == "true"
