import pandas as pd
import pytest

from bikeops.ingestion.loader import RAW_COLUMNS, TARGET, SchemaError, load_raw
from tests.conftest import HEADER, RAW_CSV, ROWS, write_csv


def test_columns_are_snake_case_with_timestamp_first(sample_csv):
    df = load_raw(sample_csv)
    expected = ["timestamp", *[c for c in RAW_COLUMNS.values() if c != "date"]]
    assert list(df.columns) == expected


def test_timestamp_combines_day_first_date_and_hour(sample_csv):
    df = load_raw(sample_csv)
    assert df["timestamp"].iloc[0] == pd.Timestamp("2017-12-01 00:00")
    assert df["timestamp"].iloc[1] == pd.Timestamp("2017-12-01 01:00")
    # 02/12 is 2 December, not 12 February
    assert df["timestamp"].iloc[2] == pd.Timestamp("2017-12-02 00:00")


def test_rows_are_sorted_by_time(sample_csv):
    assert load_raw(sample_csv)["timestamp"].is_monotonic_increasing


def test_flags_become_booleans(sample_csv):
    df = load_raw(sample_csv)
    last = df.iloc[-1]
    assert last["is_holiday"]
    assert not last["is_functioning_day"]
    assert df["is_holiday"].dtype == bool


def test_types(sample_csv):
    df = load_raw(sample_csv)
    assert pd.api.types.is_integer_dtype(df[TARGET])
    assert pd.api.types.is_float_dtype(df["temperature_c"])
    assert isinstance(df["season"].dtype, pd.CategoricalDtype)


def test_missing_column_is_rejected(tmp_path):
    header = HEADER.replace(",Functioning Day", "")
    rows = [r.rsplit(",", 1)[0] for r in ROWS]
    with pytest.raises(SchemaError, match="Functioning Day"):
        load_raw(write_csv(tmp_path / "bad.csv", header, rows))


def test_unexpected_flag_value_is_rejected(tmp_path):
    rows = [ROWS[0].replace("No Holiday", "Maybe")]
    with pytest.raises(SchemaError, match="Maybe"):
        load_raw(write_csv(tmp_path / "bad.csv", rows=rows))


@pytest.mark.skipif(not RAW_CSV.exists(), reason="raw data not downloaded")
def test_real_file_is_one_full_hourly_year():
    df = load_raw(RAW_CSV)
    assert len(df) == 365 * 24
    assert df["timestamp"].min() == pd.Timestamp("2017-12-01 00:00")
    assert df["timestamp"].max() == pd.Timestamp("2018-11-30 23:00")
    # no gaps and no duplicate hours
    assert df["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert df.notna().all().all()
