"""Load the champion of each horizon: from the registry, or from an exported folder.

The exported folder holds everything needed to serve, so containers need neither the MLflow
server nor the paths of the computer that trained the models.

    python -m bikeops.inference.champions       export the current champions
"""

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from bikeops.config import ROOT, load_params
from bikeops.features import FeatureConfig
from bikeops.registry.registry import CHAMPION, Registry, RegistryError
from bikeops.training.tracking import configure

INDEX = "champions.json"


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

    def details(self) -> dict[str, Any]:
        """Everything but the model itself."""
        values = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "model"}
        return {**values, "config": asdict(self.config)}


def load_model(uri: str) -> Any:
    model = mlflow.pyfunc.load_model(uri)
    model.predict(model.input_example)  # fail here rather than on the first request
    return model


def load_champion(experiment: str, horizon: int) -> Champion:
    """The feature settings come from the model's own run, not from today's params.yaml."""
    name = f"{experiment}-{horizon}h"
    version = Registry(name, limits={}).require(CHAMPION)
    run = mlflow.get_run(version.run_id)
    trained_with = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/params.yaml")
    report = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/report.json")
    return Champion(
        name=name,
        version=str(version.version),
        run_id=version.run_id,
        config=FeatureConfig.from_params(trained_with, horizon),
        model=load_model(f"models:/{name}/{version.version}"),
        git_commit=run.data.tags["git_commit"],
        trained_until=run.data.params["trained_until"],
        promoted_at=version.tags.get("promoted_at"),
        test_scores=report["test"][report["winner"]],
    )


def load_from_registry(params: dict[str, Any]) -> dict[int, Champion]:
    configure(params)
    horizons = params["forecast"]["horizons_hours"]
    return {h: load_champion(params["tracking"]["experiment"], h) for h in horizons}


def export(champions: dict[int, Champion], out: Path) -> None:
    """Add the champions to ``out``, then switch the index to them in one step.

    A reader sees either the old set or the new one, never a mixture.
    """
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for horizon, champion in champions.items():
        folder = f"{champion.name}-{champion.run_id}"
        if not (out / folder / "MLmodel").exists():
            uri = f"models:/{champion.name}/{champion.version}"
            mlflow.artifacts.download_artifacts(uri, dst_path=str(out / folder))
        load_model(str(out / folder))  # the copy must work, not only the original
        index[horizon] = {"folder": folder, **champion.details()}
    tmp = out / f"{INDEX}.tmp"
    tmp.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out / INDEX)


def load_exported(folder: Path) -> dict[int, Champion]:
    index = json.loads((folder / INDEX).read_text(encoding="utf-8"))
    champions = {}
    for horizon, entry in index.items():
        model = load_model(str(folder / entry.pop("folder")))
        c = entry.pop("config")
        config = FeatureConfig(**{**c, "lags": tuple(c["lags"]), "windows": tuple(c["windows"])})
        champions[int(horizon)] = Champion(**entry, config=config, model=model)
    return champions


def main() -> int:
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    params = load_params()
    out = ROOT / params["serving"]["champions_dir"]
    try:
        champions = load_from_registry(params)
    except RegistryError as exc:
        print(f"ERROR: {exc}; run `make register` and `make promote` first", file=sys.stderr)
        return 1
    export(champions, out)
    for c in champions.values():
        print(f"exported {c.name} version {c.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
