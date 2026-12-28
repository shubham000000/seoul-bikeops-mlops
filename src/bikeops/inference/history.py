"""Build the features for one forecast from the demand that was known when it is made."""

import pandas as pd

from bikeops.features import FeatureConfig, build_features
from bikeops.features.build import WEATHER, repair_humidity

HOUR = pd.Timedelta(hours=1)


class NoHistory(ValueError):
    """The demand needed for this forecast is not available."""


class History:
    """Past demand and weather, one row per hour. For now the validated dataset."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.set_index("timestamp", drop=False)
        self.tables: dict[FeatureConfig, pd.DataFrame] = {}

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
        """One row of model input for ``time``, made ``config.horizon`` hours before it."""
        return self.features_for([(time, weather, is_holiday)], config)

    def features_for(
        self, wanted: list[tuple[pd.Timestamp, dict[str, float], bool]], config: FeatureConfig
    ) -> pd.DataFrame:
        """One row for each (time, weather, is_holiday), all in one step.

        A request about the past cannot see what happened next: see ``table``.
        """
        times, weather, holidays = zip(*wanted, strict=True)
        self.check(times, config)
        rows = self.table(config).loc[list(times)].reset_index(drop=True)
        rows["is_holiday"] = [int(h) for h in holidays]
        if config.weather == "target_hour":
            given = pd.DataFrame(list(weather))[WEATHER].astype(float)
            rows[WEATHER] = given.assign(humidity_pct=repair_humidity(given))
        return rows

    def check(self, times: tuple[pd.Timestamp, ...], config: FeatureConfig) -> None:
        """Refuse hours without enough known demand before them."""
        needed = max(*config.lags, *config.windows, config.horizon) + config.horizon
        low, high = self.df.index[0] + needed * HOUR, self.last + config.horizon * HOUR
        if min(times) < low or max(times) > high:
            raise NoHistory(
                f"a {config.horizon} h forecast is available from {low:%Y-%m-%d %H:%M} "
                f"to {high:%Y-%m-%d %H:%M}"
            )

    def table(self, config: FeatureConfig) -> pd.DataFrame:
        """The features of every hour, calculated once and then only looked up.

        Safe, because each demand feature only uses hours up to ``config.horizon`` before its own.
        """
        if config not in self.tables:
            after = pd.date_range(
                self.last + HOUR, periods=config.horizon, freq="h", unit=self.df.index.unit
            )
            hours = self.df.reindex(self.df.index.append(after))
            hours["timestamp"] = hours.index
            for name in ("is_holiday", "is_functioning_day"):
                hours[name] = hours[name].eq(True)
            self.tables[config] = build_features(hours, config)
        return self.tables[config]
