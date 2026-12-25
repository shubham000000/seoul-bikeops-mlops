"""Does the drift check stay quiet in normal weeks and speak up when the data breaks?

On the real dataset, with weeks the models were not trained on.
"""

import pytest

from bikeops.config import ROOT, load_params
from bikeops.monitoring.drift import distance, drift_limits, training_reference
from bikeops.training.split import split_points
from bikeops.training.train import load_processed

PARAMS = load_params()
CONFIG = PARAMS["monitoring"]
pytestmark = pytest.mark.skipif(
    not (ROOT / PARAMS["data"]["processed_path"]).exists(), reason="needs the processed dataset"
)


@pytest.fixture(scope="module")
def setting():
    df = load_processed(PARAMS)
    reference = training_reference(df, PARAMS["split"])
    limits = drift_limits(reference, CONFIG["window_hours"], CONFIG["limit_quantile"])
    first, _ = split_points(len(df), PARAMS["split"]["train"], PARAMS["split"]["validation"])
    everything = training_reference(df, {"train": 1.0, "validation": 0.0})
    size = CONFIG["window_hours"]
    starts = range(first, len(df) - size + 1, size)
    return reference, limits, [everything.iloc[s : s + size] for s in starts]


def test_most_normal_weeks_raise_no_alarm(setting):
    reference, limits, weeks = setting
    alarms = [
        any(distance(reference[c], week[c]) >= limits[c] for c in limits if week[c].notna().any())
        for week in weeks
    ]
    assert len(weeks) == 15
    assert sum(alarms) <= 2


@pytest.mark.parametrize(
    ("column", "factor", "offset"),
    [
        pytest.param("temperature_c", 1.8, 32, id="fahrenheit"),
        pytest.param("wind_speed_ms", 3.6, 0, id="wind in km/h"),
        pytest.param("wind_speed_ms", 0, 0, id="dead wind sensor"),
        pytest.param("humidity_pct", 0.01, 0, id="humidity as a fraction"),
        pytest.param("visibility_10m", 10, 0, id="visibility in metres"),
        pytest.param("solar_radiation_mj_m2", 0, 0, id="dead light sensor"),
    ],
)
def test_broken_inputs_are_noticed_in_every_week(setting, column, factor, offset):
    reference, limits, weeks = setting
    for week in weeks:
        broken = week[column] * factor + offset
        assert distance(reference[column], broken) >= limits[column]
