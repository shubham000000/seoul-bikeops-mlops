import pytest
from prefect.testing.utilities import prefect_test_harness

from bikeops.registry.registry import CHAMPION, Registry
from pipelines import flows
from pipelines.serve import deployments
from tests.registry_fixtures import NAME


@pytest.fixture(scope="module", autouse=True)
def prefect():
    with prefect_test_harness():
        yield


@pytest.fixture
def stages(monkeypatch):
    """Records which DVC stages were asked for, and in which order."""
    asked = []

    def fake(stage):
        asked.append(stage)
        return True

    monkeypatch.setattr(flows, "run_stage", fake)
    monkeypatch.delenv("BIKEOPS_DATABASE_URL", raising=False)
    monkeypatch.setattr(flows.download, "retry_delay_seconds", 0)
    return asked


@pytest.fixture
def one_horizon(monkeypatch):
    params = flows.load_params()
    params["forecast"]["horizons_hours"] = [24]
    monkeypatch.setattr(flows, "load_params", lambda: params)


def test_training_prepares_a_challenger_but_never_promotes(stages, train, one_horizon):
    train(100)
    (result,) = flows.train_challenger()
    assert stages == ["download", "validate", "train@24"]
    assert result["outcome"] == "ready for approval"
    registry = Registry(NAME, {})
    assert registry.get(CHAMPION) is None

    registry = Registry(NAME, flows.load_params()["registry"])
    registry.promote()
    (again,) = flows.train_challenger()  # nothing was retrained
    assert again["outcome"] == "no new model"

    train(130)
    (worse,) = flows.train_challenger()
    assert (worse["outcome"], worse["failed_gates"]) == ("refused", ["beats champion"])
    assert registry.get(CHAMPION).version == 1


def test_invalid_data_stops_everything_and_is_not_retried(stages, monkeypatch):
    def fail(stage):
        stages.append(stage)
        if stage == "validate":
            raise flows.StageFailed("batch rejected")

    monkeypatch.setattr(flows, "run_stage", fail)
    for flow in flows.FLOWS.values():
        stages.clear()
        with pytest.raises(flows.StageFailed, match="batch rejected"):
            flow()
        assert stages == ["download", "validate"]


def test_a_failed_download_is_tried_again(stages, monkeypatch):
    def flaky(stage):
        stages.append(stage)
        if stages == ["download"]:
            raise flows.StageFailed("no network")
        return False

    monkeypatch.setattr(flows, "run_stage", flaky)
    assert flows.refresh_data() == {"data_changed": False, "actual_hours_saved": 0}
    assert stages == ["download", "download", "validate"]


def test_schedules_are_valid_and_cannot_overlap():
    planned = {d.flow_name: d for d in deployments()}
    assert set(planned) == set(flows.FLOWS)
    for d in planned.values():
        assert d.concurrency_limit == 1
        assert d.schedules[0].schedule.timezone == "Asia/Seoul"
