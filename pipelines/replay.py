"""Replay the held-out months hour by hour, as if they were happening now.

    python -m pipelines.replay --days 7 [--speed 24] [--fresh]

Each simulated hour: the demand of that hour becomes known, then the API is asked for the next
hour and for the same hour tomorrow. Accuracy therefore builds up the way it would in production.

The dataset has no weather forecasts, only observations. Realistic errors are added to them, larger
for tomorrow than for the next hour; `--weather-error 0` replays perfect forecasts instead.
"""

import argparse
import os
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
import pandas as pd

from bikeops.config import load_params
from bikeops.database.actuals import actual_rows
from bikeops.database.store import PredictionStore
from bikeops.features.build import WEATHER
from bikeops.training.train import load_processed
from bikeops.validation.schema import WEATHER_RANGES

HOUR = pd.Timedelta(hours=1)
SEOUL = "Asia/Seoul"
RETRY_DELAYS = (0.5, 2.0, 5.0)


def forecast_weather(
    row: pd.Series, horizon: int, errors: dict[str, float], scale: float, seed: int
) -> dict[str, float]:
    """The recorded weather with the error a forecast made ``horizon`` hours ahead might have.

    The same hour always gets the same error, so a replay can be repeated exactly.
    """
    weather = {name: float(row[name]) for name in WEATHER}
    if scale == 0:
        return weather
    size = scale * min(1.0, 0.3 + 0.7 * horizon / 24)
    rng = np.random.default_rng([seed, horizon, int(row["timestamp"].timestamp())])
    for name, error in errors.items():
        noise = rng.normal(0, error * size)
        if name in ("rainfall_mm", "solar_radiation_mj_m2"):
            weather[name] *= float(np.exp(noise))  # a dry hour stays dry, and night stays dark
        else:
            weather[name] += float(noise)
        low, high = WEATHER_RANGES[name]
        weather[name] = float(np.clip(weather[name], low, high))
    weather["dew_point_c"] = min(weather["dew_point_c"], weather["temperature_c"])
    return weather


@dataclass
class Result:
    hours: int = 0
    forecasts: int = 0
    failed_requests: int = 0
    milliseconds: list[float] = field(default_factory=list)


class Replay:
    def __init__(
        self,
        df: pd.DataFrame,
        store: PredictionStore,
        api: httpx.Client,
        config: dict[str, Any],
        horizons: list[int],
        weather_error: float = 1.0,
        sleep=time.sleep,
    ):
        self.df = df.set_index("timestamp", drop=False)
        self.store, self.api, self.config = store, api, config
        self.horizons, self.weather_error, self.sleep = horizons, weather_error, sleep
        self.result = Result()

    def requests(self, now: pd.Timestamp) -> list[dict[str, Any]]:
        wanted = []
        for horizon in self.horizons:
            target = now + horizon * HOUR
            if target not in self.df.index:
                continue  # the dataset ends here
            row = self.df.loc[target]
            weather = forecast_weather(
                row,
                horizon,
                self.config["weather_error"],
                self.weather_error,
                self.config["seed"],
            )
            wanted.append(
                {
                    "forecast_time": target.tz_localize(SEOUL).isoformat(),
                    "horizon_hours": horizon,
                    "weather": weather,
                    "is_holiday": bool(row["is_holiday"]),
                }
            )
        return wanted

    def ask(self, items: list[dict[str, Any]]) -> bool:
        """Like a real client: try again after a short failure, then give up and go on."""
        for delay in (*RETRY_DELAYS, None):
            started = time.perf_counter()
            try:
                response = self.api.post("/api/v1/predict/batch", json={"requests": items})
                if response.status_code < 500:
                    response.raise_for_status()  # a 4xx is our own mistake: stop the replay
                    self.result.milliseconds.append((time.perf_counter() - started) * 1000)
                    self.result.forecasts += len(items)
                    return True
            except httpx.TransportError:
                pass
            if delay is not None:
                self.sleep(delay)
        self.result.failed_requests += 1
        return False

    def run(self, start: pd.Timestamp, hours: int) -> Iterator[pd.Timestamp]:
        """Yields every simulated hour after it was handled."""
        for now in pd.date_range(start, periods=hours, freq="h"):
            if now not in self.df.index:
                return
            self.store.save_actuals(actual_rows(self.df.loc[[now]]))
            if items := self.requests(now):
                self.ask(items)
            self.result.hours += 1
            yield now


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="pipelines.replay")
    p.add_argument("--days", type=float, default=7)
    p.add_argument("--start", type=pd.Timestamp, help="default: continue where the last one ended")
    p.add_argument("--speed", type=float, default=0, help="simulated hours per second; 0: no wait")
    p.add_argument("--weather-error", type=float, default=1.0, help="0: perfect weather forecasts")
    p.add_argument(
        "--fresh", action="store_true", help="first forget the forecasts and demand of the replay"
    )
    p.add_argument("--api", default=os.environ.get("BIKEOPS_API_URL", "http://127.0.0.1:8000"))
    return p.parse_args(argv)


def show(store: PredictionStore, start: pd.Timestamp, now: pd.Timestamp) -> None:
    since = start.tz_localize(SEOUL).to_pydatetime()
    scores = [
        f"{m.model_name} v{m.model_version}: MAE {m.mae:.0f} over {m.hours} h"
        for m in store.performance(since)
    ]
    print(f"{now:%Y-%m-%d}  " + ("   ".join(scores) or "nothing to score yet"), flush=True)


def main(argv: list[str]) -> int:
    args = parse(argv)
    url = os.environ.get("BIKEOPS_DATABASE_URL")
    if not url:
        print("BIKEOPS_DATABASE_URL is not set", file=sys.stderr)
        return 1
    params = load_params()
    begin = pd.Timestamp(params["replay"]["start"])
    store = PredictionStore.connect(url)
    if args.fresh:
        store.forget_since(begin.tz_localize(SEOUL).to_pydatetime())
    last = store.last_actual()
    known_until = (
        last.astimezone(begin.tz_localize(SEOUL).tz).replace(tzinfo=None) if last else None
    )
    following = max(begin, pd.Timestamp(known_until) + HOUR) if known_until else begin
    start = args.start or following

    df = load_processed(params)
    if start > df["timestamp"].iloc[-1]:
        print("the replay has reached the end of the data; start again with --fresh")
        store.close()
        return 0
    with httpx.Client(base_url=args.api, timeout=10) as api:
        replay = Replay(
            df,
            store,
            api,
            params["replay"],
            params["forecast"]["horizons_hours"],
            args.weather_error,
        )
        try:
            for now in replay.run(start, round(args.days * 24)):
                if now.hour == 23:
                    show(store, begin, now)
                if args.speed:
                    time.sleep(1 / args.speed)
        except KeyboardInterrupt:
            print("stopped; run again to continue")
    store.close()
    r = replay.result
    print(f"{r.hours} hours, {r.forecasts} forecasts, {r.failed_requests} failed requests", end="")
    if r.milliseconds:
        middle, slow = np.percentile(r.milliseconds, [50, 95])
        print(f", answers in {middle:.0f} ms (median) and {slow:.0f} ms (95th percentile)", end="")
    print()
    return 1 if r.failed_requests else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
