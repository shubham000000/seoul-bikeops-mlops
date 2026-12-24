"""Load the actual demand of the validated dataset into the database.

    python -m bikeops.database.actuals

Safe to run again: hours that are already there are updated.
"""

import os
import sys
from typing import Any

import pandas as pd

from bikeops.config import load_params
from bikeops.database.store import PredictionStore
from bikeops.features import TARGET
from bikeops.training.train import load_processed


def actual_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    times = df["timestamp"].dt.tz_localize("Asia/Seoul")
    return [
        {"time": t.to_pydatetime(), "rentals": int(n), "is_functioning_day": bool(is_open)}
        for t, n, is_open in zip(times, df[TARGET], df["is_functioning_day"], strict=True)
    ]


def main() -> int:
    url = os.environ.get("BIKEOPS_DATABASE_URL")
    if not url:
        print("BIKEOPS_DATABASE_URL is not set", file=sys.stderr)
        return 1
    rows = actual_rows(load_processed(load_params()))
    store = PredictionStore.connect(url)
    store.save_actuals(rows)
    store.close()
    print(f"saved the actual demand of {len(rows)} hours")
    return 0


if __name__ == "__main__":
    sys.exit(main())
