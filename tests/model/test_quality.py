"""Quality gate on the real data: a model that cannot beat the baselines must not pass CI."""

import pytest

from bikeops.config import load_params
from bikeops.features import FeatureConfig
from bikeops.ingestion import load_raw
from bikeops.training.baselines import all_baselines
from bikeops.training.models import make_model
from bikeops.training.split import split_points
from bikeops.training.train import Problem
from tests.conftest import RAW_CSV

MIN_IMPROVEMENT = 0.10


@pytest.mark.skipif(not RAW_CSV.exists(), reason="raw data not downloaded")
@pytest.mark.parametrize("horizon", [1, 24])
def test_xgboost_beats_every_baseline_on_validation(horizon):
    params = load_params()
    df = load_raw(RAW_CSV)
    val_start, test_start = split_points(len(df), 0.70, 0.15)
    problem = Problem.build(df, FeatureConfig.from_params(params, horizon), [8, 18])
    val = problem.rows(val_start, test_start)
    model = make_model("xgboost", 42, 2, **params["training"]["models"]["xgboost"])
    problem.fit(model, problem.rows(0, val_start - horizon + 1))
    mae = problem.score(problem.predict(model, val))["mae"]
    best = min(problem.score(b.iloc[val])["mae"] for b in all_baselines(df, horizon).values())
    assert mae < best * (1 - MIN_IMPROVEMENT)
