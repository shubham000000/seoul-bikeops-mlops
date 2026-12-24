import copy

import numpy as np
import pandas as pd
import pytest

from bikeops.config import load_params
from bikeops.evaluation.intervals import RelativeInterval
from bikeops.evaluation.metrics import regression_metrics
from bikeops.features import TARGET
from bikeops.ingestion import load_raw
from bikeops.training.baselines import all_baselines, persistence, seasonal_naive
from bikeops.training.models import make_model
from bikeops.training.split import split_points, walk_forward
from bikeops.training.train import rounded, train_horizon
from tests.conftest import hourly_rows, write_csv


@pytest.fixture
def df(tmp_path) -> pd.DataFrame:
    """30 days with a daily cycle plus noise."""
    n = 24 * 30
    frame = load_raw(write_csv(tmp_path / "raw.csv", rows=hourly_rows(n)))
    noise = np.random.default_rng(0).normal(0, 20, n)
    frame[TARGET] = (500 + 300 * np.sin(frame["hour"] / 24 * 2 * np.pi) + noise).astype(int)
    return frame


def test_split_points_are_in_order():
    assert split_points(8760, 0.70, 0.15) == (6132, 7446)


def test_walk_forward_never_trains_on_the_future():
    folds = list(walk_forward(end=1000, folds=3, fold_hours=100, gap=23))
    assert [f[0] for _, f in folds] == [700, 800, 900]
    assert folds[-1][1][-1] == 999
    for train, fold in folds:
        assert fold[0] - train[-1] == 24  # 23 unknown hours in between


def test_walk_forward_needs_enough_rows():
    with pytest.raises(ValueError, match="not enough"):
        list(walk_forward(end=100, folds=2, fold_hours=50, gap=0))


def test_seasonal_naive_falls_back_over_closures(df):
    df.loc[200:223, "is_functioning_day"] = False
    df.loc[200:223, TARGET] = 0
    forecast = seasonal_naive(df, period=24, horizon=1)
    assert forecast[230] == df[TARGET][182]  # 24 h ago was closed, so 48 h ago
    assert forecast[300] == df[TARGET][276]


@pytest.mark.parametrize("horizon", [1, 24, 30])
def test_baselines_only_use_known_demand(df, horizon):
    t = 600
    tampered = df.copy()
    tampered.loc[t - horizon + 1 :, TARGET] = 999_999
    before, after = all_baselines(df, horizon), all_baselines(tampered, horizon)
    for name in before:
        assert before[name][t] == after[name][t]


def test_persistence_repeats_the_last_open_hour(df):
    df.loc[100:105, "is_functioning_day"] = False
    assert persistence(df, 1)[106] == df[TARGET][99]


def test_metrics_by_hand():
    ts = pd.Series(pd.to_datetime(["2018-06-01 08:00", "2018-06-02 09:00"]))  # Friday, Saturday
    m = regression_metrics(pd.Series([100, 300]), pd.Series([110.0, 270.0]), ts, peak_hours=[8])
    assert m["mae"] == 20
    assert m["rmse"] == pytest.approx(np.sqrt(500))
    assert m["wape"] == pytest.approx(0.1)
    assert m["r2"] == pytest.approx(0.95)
    assert (m["peak_mae"], m["weekday_mae"], m["weekend_mae"]) == (10, 10, 30)


def test_metrics_refuse_missing_forecasts():
    ts = pd.Series(pd.to_datetime(["2018-06-01"]))
    with pytest.raises(ValueError, match="missing"):
        regression_metrics(pd.Series([1]), pd.Series([np.nan]), ts, [8])


def test_interval_covers_the_requested_share_of_new_data():
    rng = np.random.default_rng(1)
    forecast = pd.Series(rng.uniform(100, 2000, 4000))
    y = forecast * (1 + rng.normal(0, 0.2, 4000))
    interval = RelativeInterval.fit(y[:2000], forecast[:2000], coverage=0.9)
    low, high = interval.apply(forecast[2000:])
    assert y[2000:].between(low, high).mean() == pytest.approx(0.9, abs=0.03)
    assert (low >= 0).all()


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        make_model("prophet", seed=0, n_jobs=1)


@pytest.fixture
def small_params() -> dict:
    params = copy.deepcopy(load_params())
    training = params["training"]
    training["walk_forward"] = {"folds": 2, "fold_hours": 48}
    training["xgboost_grid"] = {"max_depth": [2, 3]}
    training["models"]["xgboost"]["n_estimators"] = 40
    training["models"]["random_forest"]["n_estimators"] = 10
    return params


def test_training_end_to_end_ignores_closed_hours_and_is_reproducible(df, small_params):
    df.loc[650:660, "is_functioning_day"] = False
    df.loc[650:660, TARGET] = 0
    report, artifact, trials = train_horizon(df, 24, small_params)
    winner = report["test"][report["winner"]]
    assert winner["hours"] == len(df) - 612 - 11
    assert 0 <= winner["interval_coverage"] <= 1
    assert artifact["features"] == list(artifact["model"].feature_names_in_)
    stages = [t.stage for t in trials]
    assert (stages.count("tuning"), stages.count("validation")) == (2, 6)
    # the last label known when the first test forecast was made
    assert artifact["trained_until"] == df["timestamp"][612 - 24]
    again, *_ = train_horizon(df, 24, small_params)
    assert rounded(again) == rounded(report)
