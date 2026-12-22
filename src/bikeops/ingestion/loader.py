"""Load the raw UCI Seoul Bike Sharing Demand CSV into a clean, typed, hourly frame.

The raw file has quirks that the loader handles explicitly:
- Latin-1 encoding (the degree sign in "Temperature(°C)").
- Dates written as dd/mm/yyyy, with the hour in a separate column.
- Human-readable headers with units, renamed here to snake_case.

The output is indexed by nothing; ``timestamp`` is a regular column, sorted ascending.
"""

from pathlib import Path

import pandas as pd

# raw header -> clean name. The order is the order of the raw file.
RAW_COLUMNS: dict[str, str] = {
    "Date": "date",
    "Rented Bike Count": "rented_bike_count",
    "Hour": "hour",
    "Temperature(°C)": "temperature_c",
    "Humidity(%)": "humidity_pct",
    "Wind speed (m/s)": "wind_speed_ms",
    "Visibility (10m)": "visibility_10m",
    "Dew point temperature(°C)": "dew_point_c",
    "Solar Radiation (MJ/m2)": "solar_radiation_mj_m2",
    "Rainfall(mm)": "rainfall_mm",
    "Snowfall (cm)": "snowfall_cm",
    "Seasons": "season",
    "Holiday": "is_holiday",
    "Functioning Day": "is_functioning_day",
}

TARGET = "rented_bike_count"


class SchemaError(ValueError):
    """The raw file does not have the expected columns."""


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise SchemaError(f"missing columns: {sorted(missing)}")
    df = df[list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS)

    date = pd.to_datetime(df["date"], format="%d/%m/%Y")
    df.insert(0, "timestamp", date + pd.to_timedelta(df["hour"], unit="h"))
    df = df.drop(columns="date")

    df["is_holiday"] = _yes_no(df["is_holiday"], yes="Holiday", no="No Holiday")
    df["is_functioning_day"] = _yes_no(df["is_functioning_day"], yes="Yes", no="No")
    df["season"] = pd.Categorical(df["season"], categories=["Winter", "Spring", "Summer", "Autumn"])
    if df["season"].isna().any():
        raise SchemaError("unknown season value")

    return df.sort_values("timestamp", ignore_index=True)


def _yes_no(s: pd.Series, *, yes: str, no: str) -> pd.Series:
    unknown = set(s.unique()) - {yes, no}
    if unknown:
        raise SchemaError(f"unexpected values {sorted(unknown)}; expected {yes!r} or {no!r}")
    return s.eq(yes)
