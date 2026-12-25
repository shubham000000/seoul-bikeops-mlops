"""Rules that must hold for any input, checked on many generated ones."""

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from api.schemas import Weather
from bikeops.evaluation.intervals import RelativeInterval
from bikeops.features import TARGET, FeatureConfig, build_features
from bikeops.features.build import WEATHER
from bikeops.inference.history import History
from bikeops.validation.schema import WEATHER_RANGES

N = 24 * 12
# the default limit of 200 ms per example would fail on a busy computer
relaxed = settings(deadline=None, max_examples=40)


def hourly(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_open = rng.random(N) > 0.05
    df = pd.DataFrame({"timestamp": pd.date_range("2018-01-01", periods=N, freq="h")})
    for name, (low, high) in WEATHER_RANGES.items():
        df[name] = rng.uniform(low, high, N)
    df["is_holiday"] = rng.random(N) > 0.9
    df["is_functioning_day"] = is_open
    df[TARGET] = np.where(is_open, rng.integers(0, 3000, N), 0)
    return df


configs = st.builds(
    FeatureConfig,
    horizon=st.integers(1, 48),
    lags=st.lists(st.integers(1, 72), min_size=1, max_size=4, unique=True).map(tuple),
    windows=st.lists(st.integers(2, 72), min_size=1, max_size=3, unique=True).map(tuple),
    weather=st.sampled_from(["target_hour", "lagged"]),
)


@relaxed
@given(configs, st.integers(0, 2**32 - 1), st.integers(150, N - 1))
def test_no_configuration_can_see_the_future(config, seed, t):
    df = hourly(seed)
    changed = df.copy()
    known_until = t - config.horizon
    changed.loc[known_until + 1 :, TARGET] = 10**6
    changed.loc[known_until + 1 :, "is_functioning_day"] = True
    if config.weather == "lagged":
        changed.loc[known_until + 1 :, WEATHER] = -999.0
    before, after = build_features(df, config), build_features(changed, config)
    pd.testing.assert_series_equal(before.loc[t], after.loc[t])


@relaxed
@given(configs, st.integers(0, 2**32 - 1), st.integers(150, N - 1))
def test_serving_equals_training_for_every_configuration(config, seed, t):
    df = hourly(seed)
    history, time = History(df), df["timestamp"][t]
    served = history.features(time, config, *history.recorded(time)).reset_index(drop=True)
    trained_on = build_features(df, config).loc[[t]].reset_index(drop=True)
    pd.testing.assert_frame_equal(served, trained_on)


@given(st.floats(-5, 0), st.floats(0, 5), st.lists(st.floats(0, 5000), min_size=1, max_size=20))
def test_a_forecast_is_always_inside_its_interval(lower, upper, values):
    forecast = pd.Series(values)
    low, high = RelativeInterval(lower, upper).apply(forecast)
    assert (low >= 0).all()
    assert (low <= forecast).all() and (forecast <= high).all()


@given(st.fixed_dictionaries({n: st.floats(a, b) for n, (a, b) in WEATHER_RANGES.items()}))
def test_the_api_accepts_all_weather_that_validation_accepts(weather):
    assert Weather(**weather).model_dump() == weather
