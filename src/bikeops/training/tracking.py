"""Record training runs in MLflow.

One experiment per horizon, because errors at different horizons are not comparable. Each training
run is a parent run holding the final model and its test metrics, with one child run per tuning
trial, model and baseline.
"""

import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

# must be set before mlflow is imported; it reports usage to its makers by default
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from bikeops.config import ROOT  # noqa: E402
from bikeops.features import TARGET  # noqa: E402
from bikeops.inference.forecaster import DemandForecaster  # noqa: E402

# written by the pipeline while it runs, so a change there is not a change of code
PIPELINE_OUTPUTS = ["dvc.lock", "reports"]
PACKAGES = ["mlflow", "numpy", "pandas", "scikit-learn", "xgboost"]


@dataclass
class Trial:
    """One fitted (or naive) candidate and its score."""

    name: str
    stage: str  # tuning | validation
    metrics: dict[str, float]
    seconds: float
    settings: dict[str, Any] = field(default_factory=dict)


def configure(params: dict[str, Any], root: Path = ROOT) -> None:
    """Use the local database, unless MLFLOW_TRACKING_URI points somewhere else."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(f"sqlite:///{root / params['tracking']['database']}")


def select_experiment(params: dict[str, Any], horizon: int, root: Path = ROOT) -> None:
    name = f"{params['tracking']['experiment']}-{horizon}h"
    if mlflow.get_experiment_by_name(name) is None:
        local = mlflow.get_tracking_uri().startswith("sqlite")
        artifacts = (root / params["tracking"]["artifacts"]).as_uri() if local else None
        mlflow.create_experiment(name, artifact_location=artifacts)
    mlflow.set_experiment(name)


def code_version(root: Path = ROOT) -> dict[str, str]:
    """The commit being run, and whether uncommitted changes make it unreliable."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        ignored = [f":(exclude){path}" for path in PIPELINE_OUTPUTS]
        dirty = bool(git("status", "--porcelain", "--", ".", *ignored))
        return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": str(dirty).lower()}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_training(
    report: dict[str, Any],
    artifact: dict[str, Any],
    trials: list[Trial],
    params: dict[str, Any],
    data_path: Path,
    code: dict[str, str],
    seconds: float,
) -> str:
    """Log one training run to the selected experiment and return its run ID."""
    winner, test = report["winner"], report["test"]
    config = artifact["feature_config"]
    with mlflow.start_run(run_name=f"train-{winner}") as run:
        mlflow.set_tags({**code, "stage": "final", "data_sha256": file_sha256(data_path)})
        data = pd.read_csv(data_path)
        mlflow.log_input(
            mlflow.data.from_pandas(
                data, source=str(data_path), targets=TARGET, name=data_path.stem
            ),
            context="training",
        )
        mlflow.log_params(
            {
                "model": winner,
                **report["settings"],
                "seed": params["training"]["seed"],
                "horizon_hours": report["horizon_hours"],
                "lags_hours": config.lags,
                "rolling_windows_hours": config.windows,
                "weather": config.weather,
                "trained_until": artifact["trained_until"],
                "best_baseline": report["best_baseline"],
            }
        )
        mlflow.log_metrics(
            {
                **{f"validation_{k}": v for k, v in report["validation"][winner].items()},
                **{f"test_{k}": v for k, v in test[winner].items()},
                "test_mae_lagged_weather": test[f"{winner}_lagged_weather"]["mae"],
                "test_mae_best_baseline": test[report["best_baseline"]]["mae"],
                "test_mae_improvement": report["test_mae_improvement"],
                "training_seconds": seconds,
            }
        )
        mlflow.log_dict(report, "report.json")
        mlflow.log_dict(params, "params.yaml")
        mlflow.log_dict({"features": artifact["features"]}, "features.json")

        forecaster = DemandForecaster(artifact["model"], artifact["interval"])
        example = artifact["example"]
        mlflow.pyfunc.log_model(
            name="model",
            python_model=forecaster,
            input_example=example,  # the registry uses it as a smoke test
            signature=mlflow.models.infer_signature(example, forecaster.predict(None, example)),
            pip_requirements=[f"{p}=={version(p)}" for p in PACKAGES],
        )

        for trial in trials:
            with mlflow.start_run(run_name=trial.name, nested=True):
                mlflow.set_tags({**code, "stage": trial.stage})
                mlflow.log_params({"model": trial.name, **trial.settings})
                prefix = "cv" if trial.stage == "tuning" else trial.stage
                mlflow.log_metrics(
                    {
                        **{f"{prefix}_{k}": v for k, v in trial.metrics.items()},
                        "training_seconds": trial.seconds,
                    }
                )
    return run.info.run_id
