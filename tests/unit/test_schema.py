import numpy as np
import pandas as pd
import pandera.errors
import pytest

from bikeops.ingestion import load_raw
from bikeops.validation.schema import build_schema, find_warnings
from tests.conftest import RAW_CSV

SCHEMA = build_schema(max_missing_fraction=0.05)


@pytest.fixture
def clean(valid_csv) -> pd.DataFrame:
    return load_raw(valid_csv)


def failed_checks(df: pd.DataFrame) -> str:
    with pytest.raises(pandera.errors.SchemaErrors) as exc:
        SCHEMA.validate(df, lazy=True)
    cases = exc.value.failure_cases
    return " | ".join(f"{c}:{k}" for c, k in zip(cases["column"], cases["check"], strict=True))


def test_clean_batch_passes(clean):
    assert len(SCHEMA.validate(clean, lazy=True)) == len(clean)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("humidity_pct", 150),
        ("humidity_pct", -1),
        ("temperature_c", 80.0),
        ("rainfall_mm", -0.1),
        ("rented_bike_count", -5),
    ],
)
def test_out_of_range_value_is_rejected(clean, column, value):
    clean[column] = clean[column].astype(type(value))
    clean.loc[3, column] = value
    assert f"{column}:" in failed_checks(clean)


def test_fractional_rentals_are_rejected_not_truncated(clean):
    clean["rented_bike_count"] = clean["rented_bike_count"] + 0.5
    assert "rented_bike_count:dtype" in failed_checks(clean)


def test_missing_target_is_rejected(clean):
    clean["rented_bike_count"] = clean["rented_bike_count"].astype(float)
    clean.loc[3, "rented_bike_count"] = np.nan
    assert "rented_bike_count:not_nullable" in failed_checks(clean)


def test_missing_hours_are_rejected(clean):
    assert "gap or disorder" in failed_checks(clean.drop(index=[5, 6, 7]).reset_index(drop=True))


def test_duplicate_hour_is_rejected(clean):
    dup = pd.concat([clean, clean.iloc[[10]]]).sort_values("timestamp", ignore_index=True)
    assert "timestamp:field_uniqueness" in failed_checks(dup)


def test_hour_must_match_timestamp(clean):
    clean.loc[3, "hour"] = 9
    assert "hour does not match timestamp" in failed_checks(clean)


def test_rentals_while_closed_are_rejected(clean):
    clean.loc[3, "is_functioning_day"] = False
    assert "service was closed" in failed_checks(clean)


def test_unexpected_column_is_rejected(clean):
    assert "column_in_schema" in failed_checks(clean.assign(extra=1))


def test_missing_weather_is_tolerated_up_to_the_threshold(clean):
    clean.loc[:1, "temperature_c"] = np.nan  # 2 of 48 = 4.2%
    assert SCHEMA.validate(clean, lazy=True)["temperature_c"].isna().sum() == 2
    clean.loc[:2, "temperature_c"] = np.nan  # 3 of 48 = 6.3%
    assert "missing" in failed_checks(clean)


def test_suspect_readings_warn_without_rejecting(clean):
    assert find_warnings(clean) == []
    clean.loc[0, "humidity_pct"] = 0
    clean.loc[1, "wind_speed_ms"] = np.nan
    SCHEMA.validate(clean, lazy=True)
    humidity, wind = find_warnings(clean)
    assert "1 hours with 0% humidity" in humidity
    assert "wind_speed_ms" in wind


@pytest.mark.skipif(not RAW_CSV.exists(), reason="raw data not downloaded")
def test_real_dataset_passes_with_known_warning():
    df = build_schema(max_missing_fraction=0).validate(load_raw(RAW_CSV), lazy=True)
    assert find_warnings(df) == ["17 hours with 0% humidity (likely sensor fault)"]
