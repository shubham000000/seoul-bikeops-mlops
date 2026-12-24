"""Build the features for one forecast from the demand that was known when it is made."""

import numpy as np
import pandas as pd

from bikeops.features import TARGET, FeatureConfig, build_features
from bikeops.features.build import WEATHER

HOUR = pd.Timedelta(hours=1)


class NoHistory(ValueError):
    """The demand needed for this forecast is not available."""


class History:
    """Past demand and weather, one row per hour. For now the validated dataset."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.set_index("timestamp", drop=False)

    @property
    def last(self) -> pd.Timestamp:
        return self.df.index[-1]

    def recorded(self, time: pd.Timestamp) -> tuple[dict[str, float], bool]:
        """Weather and holiday flag as they were recorded."""
        if time not in self.df.index:
            raise NoHistory(f"no recorded weather for {time:%Y-%m-%d %H:%M}")
        row = self.df.loc[time]
        return {name: float(row[name]) for name in WEATHER}, bool(row["is_holiday"])

    def features(
        self, time: pd.Timestamp, config: FeatureConfig, weather: dict[str, float], is_holiday: bool
    ) -> pd.DataFrame:
        """One row of model input for ``time``, made ``config.horizon`` hours before it.

        Everything after that moment is cut off before the features are computed, so a request
        about the past cannot see what happened next.
        """
        made_at = time - config.horizon * HOUR
        needed = max(*config.lags, *config.windows, config.horizon)
        first, earliest = made_at - needed * HOUR, self.df.index[0]
        if first < earliest or made_at > self.last:
            low, high = (
                earliest + (needed + config.horizon) * HOUR,
                self.last + config.horizon * HOUR,
            )
            raise NoHistory(
                f"a {config.horizon} h forecast is available from {low:%Y-%m-%d %H:%M} "
                f"to {high:%Y-%m-%d %H:%M}"
            )
        known = self.df.loc[first:made_at]
        hours = pd.date_range(made_at + HOUR, time, freq="h", unit=known.index.unit)
        future = pd.DataFrame({"timestamp": hours})
        future[[TARGET, *WEATHER]] = np.nan
        future[["is_holiday", "is_functioning_day"]] = False
        future.loc[future.index[-1], WEATHER] = [weather[name] for name in WEATHER]
        future.loc[future.index[-1], "is_holiday"] = is_holiday
        frame = pd.concat([known[future.columns], future], ignore_index=True)
        return build_features(frame, config).tail(1)
