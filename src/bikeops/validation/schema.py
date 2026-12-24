"""Data-quality rules for the hourly demand table.

Two severities:
- **Errors** are rules in the Pandera schema. One failure rejects the whole batch.
- **Warnings** are readings that are suspect but recoverable. They are reported, not rejected.

Counts, hours and flags are deliberately not coerced: ``astype`` would turn 1.5 rentals into 1
and the string "maybe" into True, hiding the very problems the schema exists to catch.
"""

import pandas as pd
import pandera.pandas as pa

SEASONS = ["Winter", "Spring", "Summer", "Autumn"]

# Plausible physical limits for Seoul, wider than the observed data so that a record-breaking
# day still passes.
WEATHER_RANGES: dict[str, tuple[float, float]] = {
    "temperature_c": (-35, 45),
    "humidity_pct": (0, 100),
    "wind_speed_ms": (0, 40),
    "visibility_10m": (0, 2000),  # the sensor saturates at 2000
    "dew_point_c": (-50, 35),
    "solar_radiation_mj_m2": (0, 5),
    "rainfall_mm": (0, 150),
    "snowfall_cm": (0, 60),
}


def _weather_column(low: float, high: float, max_missing: float) -> pa.Column:
    return pa.Column(
        float,
        [
            pa.Check.in_range(low, high),
            pa.Check(
                lambda s: bool(s.isna().mean() <= max_missing),
                name="missing_fraction",
                error=f"more than {max_missing:.1%} missing",
                ignore_na=False,
            ),
        ],
        nullable=True,
        coerce=True,
    )


def _hourly_steps(df: pd.DataFrame) -> pd.Series:
    step = df["timestamp"].diff()
    return step.isna() | step.eq(pd.Timedelta(hours=1))


def build_schema(max_missing_fraction: float) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "timestamp": pa.Column("datetime64[ns]", unique=True, coerce=True),
            "rented_bike_count": pa.Column(int, pa.Check.ge(0)),
            "hour": pa.Column(int, pa.Check.in_range(0, 23)),
            **{
                name: _weather_column(low, high, max_missing_fraction)
                for name, (low, high) in WEATHER_RANGES.items()
            },
            "season": pa.Column(pd.CategoricalDtype(SEASONS), coerce=True),
            "is_holiday": pa.Column(bool),
            "is_functioning_day": pa.Column(bool),
        },
        checks=[
            # lags count rows, so one missing hour would silently shift every later lag
            pa.Check(_hourly_steps, name="hourly_steps", error="gap or disorder in hourly rows"),
            pa.Check(
                lambda df: df["hour"].eq(df["timestamp"].dt.hour),
                name="hour_matches_timestamp",
                error="hour does not match timestamp",
            ),
            pa.Check(
                lambda df: df["is_functioning_day"] | df["rented_bike_count"].eq(0),
                name="closed_means_zero",
                error="rentals recorded while the service was closed",
            ),
        ],
        strict=True,
    )


def find_warnings(df: pd.DataFrame) -> list[str]:
    warnings = []
    zero_humidity = int(df["humidity_pct"].eq(0).sum())
    if zero_humidity:
        warnings.append(f"{zero_humidity} hours with 0% humidity (likely sensor fault)")
    missing = df[list(WEATHER_RANGES)].isna().sum()
    warnings += [f"{count} missing values in {name}" for name, count in missing.items() if count]
    return warnings
