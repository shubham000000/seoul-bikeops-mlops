"""Does the model behave sensibly? A good average error can hide nonsense.

Each test changes one input for many real hours and looks at the average reaction, because a
single forecast may react in an odd way without the model being wrong.
"""

import numpy as np
import pytest

from bikeops.config import load_params
from bikeops.features import FeatureConfig
from bikeops.ingestion import load_raw
from bikeops.training.models import make_model
from bikeops.training.split import split_points
from bikeops.training.train import Problem
from tests.conftest import RAW_CSV

pytestmark = pytest.mark.skipif(not RAW_CSV.exists(), reason="raw data not downloaded")


@pytest.fixture(scope="module")
def day_ahead():
    params, df = load_params(), load_raw(RAW_CSV)
    val_start, test_start = split_points(len(df), 0.70, 0.15)
    problem = Problem.build(df, FeatureConfig.from_params(params, 24), [8, 18])
    model = make_model("xgboost", 42, 2, **params["training"]["models"]["xgboost"])
    problem.fit(model, problem.rows(0, val_start - 23))
    return model, problem.x.iloc[problem.rows(val_start, test_start)]


def change(model, x, **values) -> float:
    """Average forecast after setting columns to fixed values, relative to before."""
    return model.predict(x.assign(**values)).mean() / model.predict(x).mean() - 1


def test_rain_lowers_demand(day_ahead):
    model, x = day_ahead
    dry = x[x["rainfall_mm"] == 0]
    assert change(model, dry, rainfall_mm=5.0, humidity_pct=95.0) < -0.2


def test_frost_lowers_demand(day_ahead):
    model, x = day_ahead
    assert change(model, x, temperature_c=-10.0, dew_point_c=-20.0) < -0.2


def test_more_bikes_yesterday_means_more_today(day_ahead):
    model, x = day_ahead
    demand = [c for c in x if c.startswith(("lag_", "rolling_"))]
    assert model.predict(x.assign(**(x[demand] * 1.5))).mean() > model.predict(x).mean() * 1.05


def test_evening_is_busier_than_early_morning(day_ahead):
    model, x = day_ahead
    forecast = model.predict(x)
    assert forecast[x["hour"] == 18].mean() > 3 * forecast[x["hour"] == 4].mean()


def test_small_measurement_errors_hardly_matter(day_ahead):
    model, x = day_ahead
    noise = np.random.default_rng(0).normal(0, 0.1, len(x))
    before, after = model.predict(x), model.predict(x.assign(temperature_c=x.temperature_c + noise))
    assert np.abs(after - before).mean() < 0.05 * before.mean()


def test_missing_sensors_do_not_break_the_forecast(day_ahead):
    model, x = day_ahead
    forecast = model.predict(x.assign(visibility_10m=np.nan, solar_radiation_mj_m2=np.nan))
    assert np.isfinite(forecast).all()
