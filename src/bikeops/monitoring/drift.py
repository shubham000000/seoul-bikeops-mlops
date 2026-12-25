"""Compare the last week with the training period: inputs, forecasts, demand and accuracy.

Any single week looks "drifted" next to a year of mixed seasons, so the usual fixed limits would
raise an alarm almost every time. Here a column has drifted only if the week is more unusual than
nearly all weeks *inside* the training period were.

Drift alone is a reason to look, not to retrain: seasons change every year. Retraining is
justified when the forecasts stop being clearly better than repeating yesterday.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from scipy.stats import wasserstein_distance

from bikeops.features.build import WEATHER, open_demand
from bikeops.training.split import split_points

DAY = 24
METHOD = "wasserstein"
# a column that never changed in training would otherwise have "drifted" at a distance of zero
SMALLEST_LIMIT = 0.01
# forecasts are compared with the demand the model was trained on
COLUMNS = [*WEATHER, "forecast", "demand"]


@dataclass(frozen=True)
class Check:
    window_start: datetime
    window_end: datetime
    model_name: str
    model_version: str
    status: str  # ok, drift, degraded or not_enough_data
    hours: int
    # column: {distance, limit, drifted}
    columns: dict[str, dict[str, Any]] = field(default_factory=dict)
    scored_hours: int = 0
    mae: float | None = None
    naive_mae: float | None = None

    @property
    def improvement(self) -> float | None:
        """How much smaller the error is than that of repeating the same hour of yesterday."""
        return improvement(self.mae, self.naive_mae)

    @property
    def drifted(self) -> list[str]:
        return [name for name, c in self.columns.items() if c["drifted"]]


def improvement(mae: float | None, naive_mae: float | None) -> float | None:
    return 1 - mae / naive_mae if mae is not None and naive_mae else None


def distance(reference: pd.Series, current: pd.Series) -> float:
    """The same number Evidently calculates, in standard deviations of the reference."""
    reference, current = reference.dropna(), current.dropna()
    return wasserstein_distance(reference, current) / max(float(np.std(reference)), 0.001)


def training_reference(df: pd.DataFrame, split: dict[str, float]) -> pd.DataFrame:
    """Weather and demand of the training period. Closed hours have no demand."""
    end, _ = split_points(len(df), split["train"], split["validation"])
    demand = open_demand(df)
    return df[WEATHER].astype(float).assign(forecast=demand, demand=demand).iloc[:end]


def drift_limits(reference: pd.DataFrame, hours: int, quantile: float) -> dict[str, float]:
    """How far ordinary windows of this length are from the rest of the training period."""
    starts = range(0, len(reference) - hours + 1, DAY)

    def limit(column: pd.Series) -> float:
        distances = []
        for s in starts:
            window = column.iloc[s : s + hours]
            rest = pd.concat([column.iloc[:s], column.iloc[s + hours :]])
            if window.notna().any() and rest.notna().any():
                distances.append(distance(rest, window))
        return max(float(np.quantile(distances, quantile)), SMALLEST_LIMIT)

    limits = {name: limit(reference[name]) for name in COLUMNS if name != "forecast"}
    return {**limits, "forecast": limits["demand"]}


def compare(
    reference: pd.DataFrame, current: pd.DataFrame, limits: dict[str, float]
) -> tuple[dict[str, dict[str, Any]], Any]:
    """Run Evidently. Returns the result per column, and its report to save as a web page."""
    # demand may be unknown for the whole week, e.g. if its source is down
    columns = [name for name in COLUMNS if current[name].notna().any()]
    definition = DataDefinition(numerical_columns=columns)
    preset = DataDriftPreset(
        columns=columns,
        num_method=METHOD,
        per_column_threshold={name: limits[name] for name in columns},
    )
    report = Report([preset]).run(
        Dataset.from_pandas(current[columns].reset_index(drop=True), definition),
        Dataset.from_pandas(reference[columns].reset_index(drop=True), definition),
    )
    found = {
        m["config"]["column"]: float(m["value"])
        for m in report.dict()["metrics"]
        if "column" in m["config"]
    }
    result = {
        name: {
            "distance": round(found[name], 3),
            "limit": round(limits[name], 3),
            "drifted": found[name] >= limits[name],
        }
        for name in columns
    }
    return result, report


def check_model(
    forecasts: pd.DataFrame,
    demand: pd.Series,
    reference: pd.DataFrame,
    limits: dict[str, float],
    window: tuple[datetime, datetime],
    model: tuple[str, str],
    config: dict[str, Any],
) -> tuple[Check, Any]:
    """Check one model version over one window.

    ``forecasts`` has one row per forecast hour: the weather the model was given and its forecast.
    ``demand`` is the open-hours demand per hour, starting a day before the window.
    """
    base = dict(
        window_start=window[0],
        window_end=window[1],
        model_name=model[0],
        model_version=model[1],
        hours=len(forecasts),
    )
    if len(forecasts) < config["min_hours"]:
        return Check(status="not_enough_data", **base), None

    actual = demand.reindex(forecasts.index)
    yesterday = demand.reindex(forecasts.index - pd.Timedelta(days=1)).set_axis(forecasts.index)
    columns, report = compare(reference, forecasts.assign(demand=actual), limits)

    scored = actual.notna() & yesterday.notna()  # both errors over exactly the same hours
    mae = naive_mae = None
    if scored.sum() >= config["min_hours"]:
        mae = float((forecasts["forecast"] - actual)[scored].abs().mean())
        naive_mae = float((yesterday - actual)[scored].abs().mean())
    better = improvement(mae, naive_mae)
    if better is not None and better < config["min_improvement"]:
        status = "degraded"
    elif any(c["drifted"] for c in columns.values()):
        status = "drift"
    else:
        status = "ok"
    return (
        Check(
            status=status,
            columns=columns,
            scored_hours=int(scored.sum()),
            mae=mae,
            naive_mae=naive_mae,
            **base,
        ),
        report,
    )
