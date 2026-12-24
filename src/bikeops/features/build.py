"""Turn the validated hourly table into model features, without using the future.

A forecast for hour ``t`` made ``horizon`` hours ahead may only use demand up to ``t - horizon``.
Every demand feature is therefore shifted by at least ``horizon`` *before* it is aggregated.
Training and serving both call ``build_features``, so they cannot compute features differently.

Rows must be consecutive hours (guaranteed by validation), because lags count rows.
"""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

TARGET = "rented_bike_count"
WEATHER = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "visibility_10m",
    "dew_point_c",
    "solar_radiation_mj_m2",
    "rainfall_mm",
    "snowfall_cm",
]


@dataclass(frozen=True)
class FeatureConfig:
    """``weather`` picks which weather the model sees for hour ``t``.

    - ``target_hour``: weather at ``t``. In production this is a forecast; here it is the
      observation, i.e. a perfect forecast, so scores are optimistic.
    - ``lagged``: weather at ``t - horizon``, the last observation available when forecasting.
      Strictly leakage-free, so scores are pessimistic.
    """

    horizon: int
    lags: tuple[int, ...] = (1, 24, 168)
    windows: tuple[int, ...] = (6, 24, 168)
    weather: Literal["target_hour", "lagged"] = "target_hour"

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon must be at least 1 hour")
        if self.weather not in ("target_hour", "lagged"):
            raise ValueError(f"unknown weather mode {self.weather!r}")

    @classmethod
    def from_params(cls, params: dict[str, Any], horizon: int, **overrides: Any) -> "FeatureConfig":
        f = params["features"]
        return cls(
            horizon=horizon,
            lags=tuple(f["lags_hours"]),
            windows=tuple(f["rolling_windows_hours"]),
            **{"weather": f["weather"], **overrides},
        )

    @property
    def usable_lags(self) -> list[int]:
        return sorted({lag for lag in self.lags if lag >= self.horizon} | {self.horizon})


def open_demand(df: pd.DataFrame) -> pd.Series:
    """Demand with closed hours blanked: a zero there means "closed", not "nobody wanted a bike"."""
    return df[TARGET].astype(float).where(df["is_functioning_day"])


def repair_humidity(df: pd.DataFrame) -> pd.Series:
    """Replace 0% or missing humidity with the value implied by temperature and dew point."""
    humidity = df["humidity_pct"].astype(float)
    temp, dew = df["temperature_c"], df["dew_point_c"]
    # Magnus approximation of saturation vapour pressure
    implied = 100 * np.exp(17.625 * dew / (243.04 + dew) - 17.625 * temp / (243.04 + temp))
    return humidity.where(humidity > 0, implied.clip(0, 100))


def build_features(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """One feature row per input row, on the same index. Unknown history is NaN.

    Month and season are left out on purpose: with a single year of data, the autumn test
    period has months that training never saw.
    """
    ts, h = df["timestamp"], config.horizon
    angle = 2 * np.pi * ts.dt.hour / 24
    out: dict[str, pd.Series] = {
        "hour": ts.dt.hour,
        "hour_sin": np.sin(angle),
        "hour_cos": np.cos(angle),
        "weekday": ts.dt.dayofweek,
        "is_weekend": ts.dt.dayofweek.ge(5).astype(int),
        "is_holiday": df["is_holiday"].astype(int),
    }

    weather = df[WEATHER].assign(humidity_pct=repair_humidity(df)).astype(float)
    if config.weather == "lagged":
        weather = weather.shift(h)
    out |= {name: weather[name] for name in WEATHER}

    demand = open_demand(df)
    out |= {f"lag_{lag}h": demand.shift(lag) for lag in config.usable_lags}
    known = demand.shift(h)
    # after a closure, average whatever open hours remain if at least half the window is there
    out |= {
        f"rolling_mean_{w}h": known.rolling(w, min_periods=w // 2).mean() for w in config.windows
    }
    return pd.DataFrame(out)
