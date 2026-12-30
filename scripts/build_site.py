"""Write docs/data.json: everything the public page needs to forecast without a server.

GitHub Pages only serves files. So the page gets the finished forecasts of every day, and the
trees of the day-ahead model, to calculate made-up weather in the browser.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from bikeops.config import ROOT, load_params
from bikeops.inference.champions import load_exported
from bikeops.inference.history import HOUR, History
from bikeops.inference.service import ForecastService
from bikeops.training.train import load_processed

DAYS = pd.date_range("2018-01-01", "2018-11-30")
WEATHER = [
    "temperature_c",
    "humidity_pct",
    "dew_point_c",
    "rainfall_mm",
    "wind_speed_ms",
    "visibility_10m",
    "solar_radiation_mj_m2",
    "snowfall_cm",
]


def exact(value: float) -> float | None:
    """Nine digits keep a 32-bit number unchanged. Fewer send some hours down a wrong branch."""
    return None if pd.isna(value) else float(f"{np.float32(value):.9g}")


def model_as_lists(booster: Any) -> dict[str, Any]:
    """The trees as plain lists. A leaf has no children (-1), and its split is its value."""
    learner = json.loads(booster.save_raw("json"))["learner"]
    trees = learner["gradient_booster"]["model"]["trees"]
    return {
        "features": learner["feature_names"],
        "base": float(learner["learner_model_param"]["base_score"].strip("[]")),
        "trees": [
            {
                "left": tree["left_children"],
                "right": tree["right_children"],
                "feature": tree["split_indices"],
                "split": [exact(value) for value in tree["split_conditions"]],
                "missing_left": [int(value) for value in tree["default_left"]],
            }
            for tree in trees
        ],
    }


def test_scores(horizon: int) -> dict[str, float]:
    """Errors on the test period, as in the README."""
    report = json.loads((ROOT / f"reports/metrics_{horizon}h.json").read_text(encoding="utf-8"))
    ours, simple = report["test"][report["winner"]], report["test"][report["best_baseline"]]
    return {"model": ours["mae"], "simple_rule": simple["mae"], "hours": ours["hours"]}


def main() -> None:
    params = load_params()
    champions = load_exported(ROOT / params["serving"]["champions_dir"])
    history = History(load_processed(params))
    service = ForecastService(history, champions)

    forecasts = {}
    for day in DAYS:
        _, hours = service.next_day(day - HOUR)
        forecasts[f"{day:%Y-%m-%d}"] = [
            [round(f.predicted), round(f.lower), round(f.upper)] for f in hours
        ]

    # what the model knows before any weather is chosen, for every hour of every day
    day_ahead = champions[24]
    table = history.table(day_ahead.config).drop(columns=WEATHER)
    table["is_holiday"] = 0  # the web page never sets the holiday flag either
    table = table.loc[DAYS[0] : DAYS[-1] + 23 * HOUR]
    known = [[exact(value) for value in row] for row in table.to_numpy(float).tolist()]

    data = {
        "forecasts": forecasts,
        "known_features": list(table.columns),
        "known": known,
        "model": model_as_lists(day_ahead.model.unwrap_python_model().model.get_booster()),
        "scores": {str(h): test_scores(h) for h in champions},
    }
    out = ROOT / "docs/data.json"
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(
        f"wrote {out.relative_to(ROOT)}: {len(forecasts)} days, {out.stat().st_size / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    main()
