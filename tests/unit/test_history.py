import numpy as np
import pandas as pd
import pytest

from bikeops.config import load_params
from bikeops.features import TARGET, FeatureConfig, build_features
from bikeops.inference.history import HOUR, History, NoHistory
from bikeops.ingestion import load_raw
from tests.conftest import RAW_CSV, hourly_rows, write_csv

PARAMS = load_params()


@pytest.fixture
def df(tmp_path) -> pd.DataFrame:
    frame = load_raw(write_csv(tmp_path / "raw.csv", rows=hourly_rows(24 * 20)))
    frame[TARGET] = np.random.default_rng(0).integers(100, 900, len(frame))
    frame["temperature_c"] = np.linspace(-5, 5, len(frame))
    return frame


def served(history: History, time: pd.Timestamp, config: FeatureConfig) -> pd.DataFrame:
    return history.features(time, config, *history.recorded(time))


@pytest.mark.parametrize("weather", ["target_hour", "lagged"])
@pytest.mark.parametrize("horizon", [1, 24])
def test_serving_and_training_compute_the_same_features(df, horizon, weather):
    df.loc[380:390, "is_functioning_day"] = False
    df.loc[380:390, TARGET] = 0
    config = FeatureConfig.from_params(PARAMS, horizon, weather=weather)
    trained_on = build_features(df, config)
    history = History(df)
    for i in (250, 385, 400, 470):
        row = served(history, df["timestamp"][i], config).reset_index(drop=True)
        expected = trained_on.iloc[[i]].reset_index(drop=True)
        pd.testing.assert_frame_equal(row, expected)


@pytest.mark.skipif(not RAW_CSV.exists(), reason="raw data not downloaded")
@pytest.mark.parametrize("horizon", [1, 24])
def test_same_features_on_the_real_data(horizon):
    df = load_raw(RAW_CSV)
    config = FeatureConfig.from_params(PARAMS, horizon)
    trained_on, history = build_features(df, config), History(df)
    for i in range(200, len(df), 397):
        row = served(history, df["timestamp"][i], config).reset_index(drop=True)
        pd.testing.assert_frame_equal(row, trained_on.iloc[[i]].reset_index(drop=True))


@pytest.mark.parametrize("horizon", [1, 24])
def test_later_demand_cannot_change_a_forecast(df, horizon):
    config = FeatureConfig.from_params(PARAMS, horizon)
    time = df["timestamp"][400]
    weather = History(df).recorded(time)
    before = History(df).features(time, config, *weather)
    df.loc[400 - horizon + 1 :, TARGET] = 999_999
    pd.testing.assert_frame_equal(before, History(df).features(time, config, *weather))


def test_forecast_beyond_the_last_known_hour(df):
    config = FeatureConfig.from_params(PARAMS, 24)
    history = History(df)
    weather, _ = history.recorded(history.last)
    row = history.features(history.last + 24 * HOUR, config, weather, True)
    assert row["is_holiday"].item() == 1
    assert row["lag_24h"].item() == df[TARGET].iloc[-1]


def test_times_without_enough_history_are_refused(df):
    config = FeatureConfig.from_params(PARAMS, 24)
    history = History(df)
    weather, _ = history.recorded(history.last)
    first = df["timestamp"][168 + 24]
    history.features(first, config, weather, False)
    for time in (first - HOUR, history.last + 25 * HOUR):
        with pytest.raises(NoHistory, match="available from 2017-12-09 00:00 to 2017-12-21 23:00"):
            history.features(time, config, weather, False)


def test_many_hours_at_once_equal_one_by_one(df):
    config = FeatureConfig.from_params(PARAMS, 24)
    history = History(df)
    wanted = [(df["timestamp"][i], *history.recorded(df["timestamp"][i])) for i in (300, 301, 400)]
    together = history.features_for(wanted, config)
    alone = [history.features(time, config, weather, day) for time, weather, day in wanted]
    pd.testing.assert_frame_equal(together, pd.concat(alone, ignore_index=True))
