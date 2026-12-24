"""Train and evaluate one model per forecast horizon.

    python -m bikeops.training.train [horizon ...]

Protocol, per horizon:
1. XGBoost settings are chosen by walk-forward validation inside the training period.
2. Every model is fitted on the training period and compared on the validation period.
3. The winner's validation errors calibrate its prediction interval.
4. The winner is refitted on training + validation and scored once on the test period, next to
   the baselines. The test period plays no part in any choice.

Closed hours are neither trained on nor scored: demand is zero then by definition.
"""

import itertools
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from bikeops.config import ROOT, load_params
from bikeops.evaluation.intervals import RelativeInterval
from bikeops.evaluation.metrics import regression_metrics
from bikeops.features import TARGET, FeatureConfig, build_features
from bikeops.training.baselines import all_baselines
from bikeops.training.models import MODEL_NAMES, make_model
from bikeops.training.split import split_points, walk_forward
from bikeops.training.tracking import (
    Trial,
    code_version,
    configure,
    log_training,
    select_experiment,
)
from bikeops.validation.schema import build_schema


@dataclass
class Problem:
    """Features, target and scoring rules for one horizon."""

    df: pd.DataFrame
    x: pd.DataFrame
    horizon: int
    usable: np.ndarray  # open hours with a full week of history before them
    peak_hours: list[int]

    @classmethod
    def build(cls, df: pd.DataFrame, config: FeatureConfig, peak_hours: list[int]) -> "Problem":
        usable = df["is_functioning_day"].to_numpy() & (np.arange(len(df)) >= max(config.lags))
        return cls(df, build_features(df, config), config.horizon, usable, peak_hours)

    def rows(self, start: int, stop: int) -> np.ndarray:
        return np.flatnonzero(self.usable[start:stop]) + start

    def fit(self, model, rows: np.ndarray):
        return model.fit(self.x.iloc[rows], self.df[TARGET].iloc[rows])

    def predict(self, model, rows: np.ndarray) -> pd.Series:
        x = self.x.iloc[rows]
        return pd.Series(np.clip(model.predict(x), 0, None), index=x.index, dtype=float)

    def score(self, forecast: pd.Series) -> dict[str, float]:
        part = self.df.loc[forecast.index]
        return regression_metrics(part[TARGET], forecast, part["timestamp"], self.peak_hours)


def tune_xgboost(
    problem: Problem, train_end: int, params: dict[str, Any]
) -> tuple[dict[str, Any], list[Trial]]:
    """Return the grid point with the lowest mean MAE over the folds, and all trials."""
    cfg, wf = params["training"], params["training"]["walk_forward"]
    grid = cfg["xgboost_grid"]
    trials = []
    for values in itertools.product(*grid.values()):
        settings = {**cfg["models"]["xgboost"], **dict(zip(grid, values, strict=True))}
        started, maes = time.perf_counter(), []
        for fit_rows, fold in walk_forward(
            train_end, wf["folds"], wf["fold_hours"], gap=problem.horizon - 1
        ):
            model = make_model("xgboost", cfg["seed"], cfg["n_jobs"], **settings)
            problem.fit(model, problem.rows(0, len(fit_rows)))
            fold_rows = problem.rows(fold[0], fold[-1] + 1)
            maes.append(problem.score(problem.predict(model, fold_rows))["mae"])
        seconds = time.perf_counter() - started
        trials.append(Trial("xgboost", "tuning", {"mae": float(np.mean(maes))}, seconds, settings))
    return min(trials, key=lambda t: t.metrics["mae"]).settings, trials


def train_horizon(
    df: pd.DataFrame, horizon: int, params: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], list[Trial]]:
    """Return (report, artifact, trials) for one horizon."""
    cfg, split, ev = params["training"], params["split"], params["evaluation"]
    val_start, test_start = split_points(len(df), split["train"], split["validation"])
    config = FeatureConfig.from_params(params, horizon)
    problem = Problem.build(df, config, ev["peak_hours"])
    gap = horizon - 1
    train, val = problem.rows(0, val_start - gap), problem.rows(val_start, test_start)
    refit, test = problem.rows(0, test_start - gap), problem.rows(test_start, len(df))
    baselines = all_baselines(df, horizon)

    tuned, trials = tune_xgboost(problem, val_start, params)
    settings = {**cfg["models"], "xgboost": tuned}

    def new_model(name: str):
        return make_model(name, cfg["seed"], cfg["n_jobs"], **settings[name])

    validation = {name: problem.score(b.iloc[val]) for name, b in baselines.items()}
    trials += [Trial(name, "validation", scores, 0.0) for name, scores in validation.items()]
    val_forecasts = {}
    for name in MODEL_NAMES:
        started = time.perf_counter()
        fitted = problem.fit(new_model(name), train)
        seconds = time.perf_counter() - started
        val_forecasts[name] = problem.predict(fitted, val)
        validation[name] = problem.score(val_forecasts[name])
        trials.append(Trial(name, "validation", validation[name], seconds, settings[name]))
    winner = min(MODEL_NAMES, key=lambda m: validation[m]["mae"])
    interval = RelativeInterval.fit(
        df[TARGET].iloc[val], val_forecasts[winner], ev["interval_coverage"]
    )

    # everything is decided; only now is the test period touched
    model = problem.fit(new_model(winner), refit)
    forecast = problem.predict(model, test)
    low, high = interval.apply(forecast)
    tests = {name: problem.score(b.iloc[test]) for name, b in baselines.items()}
    # compare with whichever baseline did best on the test hours: the hardest one to beat
    best_baseline = min(baselines, key=lambda b: tests[b]["mae"])
    tests[winner] = problem.score(forecast)
    tests[winner]["interval_coverage"] = float(df[TARGET].iloc[test].between(low, high).mean())

    # the same model with only weather already observed when the forecast is made
    lagged = FeatureConfig.from_params(params, horizon, weather="lagged")
    strict = Problem.build(df, lagged, ev["peak_hours"])
    strict_forecast = strict.predict(strict.fit(new_model(winner), refit), test)
    tests[f"{winner}_lagged_weather"] = strict.score(strict_forecast)

    report = {
        "horizon_hours": horizon,
        "winner": winner,
        "settings": settings[winner],
        "best_baseline": best_baseline,
        "test_mae_improvement": 1 - tests[winner]["mae"] / tests[best_baseline]["mae"],
        "test_mae_improvement_lagged_weather": 1
        - tests[f"{winner}_lagged_weather"]["mae"] / tests[best_baseline]["mae"],
        "validation": validation,
        "test": tests,
    }
    artifact = {
        "model": model,
        "feature_config": config,
        "features": list(problem.x.columns),
        "interval": interval,
        "trained_until": df["timestamp"].iloc[refit[-1]],
        "example": problem.x.iloc[refit[-5:]],
    }
    return report, artifact, trials


def load_processed(params: dict[str, Any]) -> pd.DataFrame:
    """Read the validated table; re-validating also restores the column types."""
    data = params["data"]
    df = pd.read_csv(ROOT / data["processed_path"])
    return build_schema(data["max_missing_fraction"]).validate(df)


def rounded(value: Any) -> Any:
    """Saved precision. Below it, thread scheduling in the random forest changes the digits."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return round(value, 4) if isinstance(value, float) else value


def main(horizons: list[int] | None = None, out: Path = ROOT) -> None:
    params = load_params()
    df = load_processed(params)
    configure(params, out)
    code = code_version()  # before the reports are rewritten
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    for horizon in horizons or params["forecast"]["horizons_hours"]:
        started = time.perf_counter()
        report, artifact, trials = train_horizon(df, horizon, params)
        seconds = time.perf_counter() - started
        joblib.dump(artifact, out / "models" / f"model_{horizon}h.joblib")
        path = out / "reports" / f"metrics_{horizon}h.json"
        path.write_text(json.dumps(rounded(report), indent=2) + "\n", encoding="utf-8")
        for period in ("validation", "test"):
            table = pd.DataFrame(report[period]).T.drop(columns="hours")
            print(f"\n{horizon} h ahead, {period}\n{table.round(3).to_string()}")
        print(f"winner: {report['winner']} {report['settings']}")
        select_experiment(params, horizon, out)
        data_path = ROOT / params["data"]["processed_path"]
        run_id = log_training(report, artifact, trials, params, data_path, code, seconds)
        print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
