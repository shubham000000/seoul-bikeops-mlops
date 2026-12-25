import numpy as np
import pandas as pd
import pytest

from bikeops.config import load_params
from bikeops.features.build import WEATHER
from bikeops.monitoring.drift import (
    COLUMNS,
    check_model,
    compare,
    distance,
    drift_limits,
    training_reference,
)

CONFIG = load_params()["monitoring"]
HOURS = CONFIG["window_hours"]


def made_up(hours: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {name: rng.normal(100, 10, hours) for name in COLUMNS},
        index=pd.date_range("2018-01-01", periods=hours, freq="h", tz="Asia/Seoul"),
    )


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    return made_up(24 * 60)


@pytest.fixture(scope="module")
def limits(reference) -> dict[str, float]:
    return drift_limits(reference, HOURS, CONFIG["limit_quantile"])


def check(week, reference, limits, demand=None):
    """``week`` is what the model saw and forecast; by default demand repeats with some noise."""
    if demand is None:
        index = pd.date_range(week.index[0] - pd.Timedelta(days=1), week.index[-1], freq="h")
        demand = pd.Series(np.random.default_rng(5).normal(100, 10, len(index)), index)
        demand.loc[week.index] = week["forecast"] + 1
    result, _ = check_model(
        week[[*WEATHER, "forecast"]],
        demand,
        reference,
        limits,
        (week.index[0], week.index[-1]),
        ("bike-demand-1h", "1"),
        CONFIG,
    )
    return result


def test_our_distance_is_the_one_evidently_reports(reference, limits):
    current = made_up(HOURS, seed=1) + 7
    current.iloc[:9, 0] = np.nan
    result, _ = compare(reference, current, limits)
    assert set(result) == set(COLUMNS)
    for name, found in result.items():
        assert found["distance"] == pytest.approx(
            distance(reference[name], current[name]), abs=1e-3
        )
        assert found["drifted"] is True


def test_an_ordinary_week_is_ok_and_a_changed_sensor_is_named(reference, limits):
    week = made_up(HOURS, seed=2)
    fine = check(week, reference, limits)
    assert (fine.status, fine.drifted) == ("ok", [])
    changed = check(week.assign(wind_speed_ms=week["wind_speed_ms"] * 3.6), reference, limits)
    assert (changed.status, changed.drifted) == ("drift", ["wind_speed_ms"])


def test_lost_accuracy_matters_more_than_drift(reference, limits):
    week = made_up(HOURS, seed=2)
    index = pd.date_range(week.index[0] - pd.Timedelta(days=1), week.index[-1], freq="h")
    # one more each day, so repeating yesterday is wrong by exactly one
    demand = pd.Series(100.0 + np.arange(len(index)) // 24, index)
    result = check(week.assign(wind_speed_ms=0.0), reference, limits, demand)
    assert result.naive_mae == pytest.approx(1)
    assert result.status == "degraded"
    assert "wind_speed_ms" in result.drifted
    assert result.improvement < 0


def test_accuracy_is_not_judged_until_demand_is_known(reference, limits):
    week = made_up(HOURS, seed=2)
    index = pd.date_range(week.index[0] - pd.Timedelta(days=1), week.index[-1], freq="h")
    demand = pd.Series(np.nan, index)
    result = check(week, reference, limits, demand)
    assert (result.status, result.mae, result.improvement) == ("ok", None, None)
    assert "demand" not in result.columns
    demand.iloc[:100] = 100.0
    assert check(week, reference, limits, demand).mae is None


def test_too_few_forecasts_are_not_judged(reference, limits):
    result = check(made_up(CONFIG["min_hours"] - 1), reference, limits)
    assert (result.status, result.columns) == ("not_enough_data", {})


def test_the_reference_is_the_training_period_without_closed_hours():
    df = made_up(100).rename_axis("timestamp").reset_index()
    df["rented_bike_count"] = 5
    df["is_functioning_day"] = [False] * 10 + [True] * 90
    reference = training_reference(df, {"train": 0.7, "validation": 0.15})
    assert len(reference) == 70
    assert reference["demand"].isna().sum() == 10
