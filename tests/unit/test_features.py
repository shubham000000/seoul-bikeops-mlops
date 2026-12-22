import numpy as np
import pandas as pd
import pytest

from bikeops.config import load_params
from bikeops.features import TARGET, FeatureConfig, build_features
from bikeops.features.build import WEATHER, repair_humidity
from bikeops.ingestion import load_raw
from tests.conftest import hourly_rows, write_csv

N = 24 * 20


@pytest.fixture
def df(tmp_path) -> pd.DataFrame:
    frame = load_raw(write_csv(tmp_path / "raw.csv", rows=hourly_rows(N)))
    rng = np.random.default_rng(0)
    frame[TARGET] = rng.integers(1, 1000, N)
    frame["temperature_c"] = rng.normal(10, 5, N)
    return frame


@pytest.mark.parametrize("horizon", [1, 24])
@pytest.mark.parametrize("weather", ["target_hour", "lagged"])
def test_changing_the_future_never_changes_a_feature(df, horizon, weather):
    """The leakage test: corrupt everything unknown at forecast time, expect no difference."""
    config = FeatureConfig(horizon=horizon, weather=weather)
    t = 400
    first_unknown = t - horizon + 1
    tampered = df.copy()
    tampered.loc[first_unknown:, TARGET] = 999_999
    # target-hour weather is a declared input at t itself; nothing later may matter
    weather_from = first_unknown if weather == "lagged" else t + 1
    tampered[WEATHER] = tampered[WEATHER].astype(float)
    tampered.loc[weather_from:, WEATHER] = -999.0
    pd.testing.assert_series_equal(
        build_features(df, config).loc[t], build_features(tampered, config).loc[t]
    )


@pytest.mark.parametrize("horizon", [1, 24])
def test_most_recent_known_hour_is_used(df, horizon):
    """Counterpart of the leakage test: the newest permitted value must have an effect."""
    config = FeatureConfig(horizon=horizon)
    tampered = df.copy()
    tampered.loc[400 - horizon, TARGET] = 999_999
    changed = build_features(df, config).loc[400].ne(build_features(tampered, config).loc[400])
    assert {f"lag_{horizon}h", "rolling_mean_6h"} <= set(changed[changed].index)


def test_lag_and_rolling_values(df):
    x = build_features(df, FeatureConfig(horizon=1))
    y = df[TARGET]
    assert x.loc[300, "lag_1h"] == y[299]
    assert x.loc[300, "lag_168h"] == y[132]
    assert x.loc[300, "rolling_mean_6h"] == pytest.approx(y.loc[294:299].mean())


def test_lags_shorter_than_the_horizon_are_dropped():
    assert FeatureConfig(horizon=24).usable_lags == [24, 168]
    assert FeatureConfig(horizon=6).usable_lags == [6, 24, 168]


def test_closed_hours_become_missing_not_zero(df):
    df.loc[290:299, "is_functioning_day"] = False
    df.loc[290:299, TARGET] = 0
    x = build_features(df, FeatureConfig(horizon=1))
    assert np.isnan(x.loc[300, "lag_1h"])
    assert np.isnan(x.loc[300, "rolling_mean_6h"])
    # the 24 h window still has 14 open hours, and averages only those
    assert x.loc[300, "rolling_mean_24h"] == pytest.approx(df[TARGET].loc[276:289].mean())


def test_features_exist_for_an_hour_whose_demand_is_unknown(df):
    """Serving: the hour being forecast has no demand yet."""
    known = build_features(df, FeatureConfig(horizon=1)).iloc[-1]
    df[TARGET] = df[TARGET].astype(float)
    df.loc[df.index[-1], TARGET] = np.nan
    pd.testing.assert_series_equal(build_features(df, FeatureConfig(horizon=1)).iloc[-1], known)


def test_humidity_repair():
    frame = pd.DataFrame(
        {
            "temperature_c": [15.5, 15.5, 15.5],
            "dew_point_c": [10.4, 10.4, 10.4],
            "humidity_pct": [0, np.nan, 55],
        }
    )
    assert repair_humidity(frame).round().tolist() == [72, 72, 55]


def test_cyclical_hour_puts_midnight_next_to_23(df):
    x = build_features(df, FeatureConfig(horizon=1))[["hour_sin", "hour_cos"]]
    step = np.linalg.norm(x.loc[1] - x.loc[0])
    assert np.linalg.norm(x.loc[23] - x.loc[24]) == pytest.approx(step)


def test_config_from_params_and_bad_values():
    config = FeatureConfig.from_params(load_params(), horizon=24, weather="lagged")
    assert config.weather == "lagged"
    assert 24 in config.windows
    with pytest.raises(ValueError, match="horizon"):
        FeatureConfig(horizon=0)
    with pytest.raises(ValueError, match="weather"):
        FeatureConfig(horizon=1, weather="future")
