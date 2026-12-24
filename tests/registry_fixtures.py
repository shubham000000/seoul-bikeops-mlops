"""A throwaway MLflow registry with quickly trained models."""

import mlflow
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from bikeops.config import load_params
from bikeops.evaluation.intervals import RelativeInterval
from bikeops.inference.forecaster import DemandForecaster

NAME = "bike-demand-24h"
TAGS = {"git_dirty": "false", "git_commit": "abcdef123", "data_sha256": "d1", "stage": "final"}


def report(mae: float, peak: float = 200.0, hours: int = 100) -> dict:
    return {
        "winner": "xgboost",
        "validation": {
            "naive_24h": {"mae": 200.0},
            "naive_168h": {"mae": 250.0},
            "ridge": {"mae": 90.0},
            "xgboost": {"mae": mae, "peak_mae": peak, "hours": hours},
        },
        "test": {"xgboost": {"mae": mae + 1, "interval_coverage": 0.9}},
    }


@pytest.fixture(scope="session")
def template(tmp_path_factory):
    """An empty MLflow database, created once because that takes seconds."""
    path = tmp_path_factory.mktemp("mlflow") / "empty.db"
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{path}")
    mlflow.search_experiments()
    mlflow.set_tracking_uri(before)
    return path


@pytest.fixture
def train(tmp_path, template, monkeypatch):
    """Returns a function that logs a finished training run, like the real one does."""
    database = tmp_path / "mlflow.db"
    database.write_bytes(template.read_bytes())
    uri, before = f"sqlite:///{database}", mlflow.get_tracking_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(NAME, artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(NAME)
    x = pd.DataFrame({"lag_24h": [100.0, 200.0, 300.0]})

    def log(mae: float, interval=(-0.2, 0.3)) -> str:
        model = DemandForecaster(
            LinearRegression().fit(x, x["lag_24h"]), RelativeInterval(*interval)
        )
        with mlflow.start_run() as run:
            mlflow.set_tags(TAGS)
            mlflow.log_param("trained_until", "2018-10-05 23:00:00")
            mlflow.log_dict(report(mae), "report.json")
            mlflow.log_dict(load_params(), "params.yaml")
            mlflow.pyfunc.log_model(
                name="model", python_model=model, input_example=x, pip_requirements=["pandas"]
            )
        return run.info.run_id

    yield log
    mlflow.set_tracking_uri(before)
