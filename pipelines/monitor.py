"""Check the last week of saved forecasts for drift and lost accuracy.

    python -m pipelines.monitor [--until "2018-11-20 23:00"]

Saves the result in the database, for the API, and one Evidently web page per model in
reports/drift/. "Now" is the last hour whose demand is known, so it works with a replay.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from bikeops.config import ROOT, load_params
from bikeops.database.store import PredictionStore
from bikeops.monitoring.drift import Check, check_model, drift_limits, training_reference
from bikeops.training.train import load_processed

SEOUL = "Asia/Seoul"
REPORTS = ROOT / "reports" / "drift"


def check_all(
    store: PredictionStore,
    df: pd.DataFrame,
    params: dict[str, Any],
    until: pd.Timestamp | None = None,
    out: Path = REPORTS,
) -> list[Check]:
    """Check every model version that made forecasts in the window, and save the results."""
    config = params["monitoring"]
    end = until or store.last_actual()
    if end is None:
        return []
    end = pd.Timestamp(end).tz_convert(SEOUL)
    start = end - pd.Timedelta(hours=config["window_hours"] - 1)
    forecasts = store.forecasts_between(start, end)
    if not forecasts:
        return []
    known = store.actuals_between(start - pd.Timedelta(days=1), end)
    demand = pd.Series(
        [a.rentals if a.is_functioning_day else None for a in known],
        index=pd.DatetimeIndex([a.time for a in known], tz="UTC").tz_convert(SEOUL),
        dtype=float,
    )
    reference = training_reference(df, params["split"])
    limits = drift_limits(reference, config["window_hours"], config["limit_quantile"])

    rows = pd.DataFrame(
        {
            "time": pd.to_datetime([f.forecast_time for f in forecasts], utc=True),
            "model": [(f.model_name, f.model_version) for f in forecasts],
            "forecast": [f.predicted for f in forecasts],
        }
    ).join(pd.DataFrame([f.weather for f in forecasts], dtype=float))
    rows["time"] = rows["time"].dt.tz_convert(SEOUL)
    checks = []
    for model, group in rows.groupby("model"):
        window = (start.to_pydatetime(), end.to_pydatetime())
        check, report = check_model(
            group.set_index("time"), demand, reference, limits, window, model, config
        )
        checks.append(check)
        if report is not None:
            out.mkdir(parents=True, exist_ok=True)
            report.save_html(str(out / f"{model[0]}-v{model[1]}.html"))
    store.save_checks(checks)
    return checks


def describe(check: Check) -> str:
    text = f"{check.model_name} v{check.model_version}: {check.status} ({check.hours} hours"
    if check.improvement is not None:
        word = "better" if check.improvement >= 0 else "worse"
        text += f", MAE {check.mae:.0f}, {abs(check.improvement):.0%} {word}"
        text += " than repeating yesterday"
    text += ")"
    for name in check.drifted:
        c = check.columns[name]
        text += f"\n  {name} drifted: distance {c['distance']:.2f}, limit {c['limit']:.2f}"
    return text


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="pipelines.monitor")
    parser.add_argument("--until", type=pd.Timestamp, help="default: the last known hour")
    args = parser.parse_args(argv)
    url = os.environ.get("BIKEOPS_DATABASE_URL")
    if not url:
        print("BIKEOPS_DATABASE_URL is not set", file=sys.stderr)
        return 1
    params = load_params()
    until = args.until.tz_localize(SEOUL) if args.until else None
    store = PredictionStore.connect(url)
    try:
        checks = check_all(store, load_processed(params), params, until)
    finally:
        store.close()
    if not checks:
        print("no forecasts in this week; `make replay` creates some")
        return 0
    print(f"{checks[0].window_start:%Y-%m-%d %H:%M} to {checks[0].window_end:%Y-%m-%d %H:%M}")
    print("\n".join(map(describe, checks)))
    print(f"details: {REPORTS.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
