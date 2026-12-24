"""Load the champion model of each horizon from the registry."""

from dataclasses import dataclass
from typing import Any

import mlflow
import pandas as pd

from bikeops.features import FeatureConfig
from bikeops.registry.registry import CHAMPION, Registry


@dataclass(frozen=True)
class Champion:
    name: str
    version: str
    run_id: str
    config: FeatureConfig
    model: Any
    git_commit: str
    trained_until: str
    promoted_at: str | None
    test_scores: dict[str, float]

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        return self.model.predict(x)


def load_champion(experiment: str, horizon: int) -> Champion:
    """The feature settings come from the model's own run, not from today's params.yaml."""
    name = f"{experiment}-{horizon}h"
    version = Registry(name, limits={}).require(CHAMPION)
    run = mlflow.get_run(version.run_id)
    trained_with = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/params.yaml")
    report = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/report.json")
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version.version}")
    model.predict(model.input_example)  # fail here rather than on the first request
    return Champion(
        name=name,
        version=str(version.version),
        run_id=version.run_id,
        config=FeatureConfig.from_params(trained_with, horizon),
        model=model,
        git_commit=run.data.tags["git_commit"],
        trained_until=run.data.params["trained_until"],
        promoted_at=version.tags.get("promoted_at"),
        test_scores=report["test"][report["winner"]],
    )
