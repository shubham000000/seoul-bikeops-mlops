import logging
import subprocess
import sys

import pytest
from prefect.testing.utilities import prefect_test_harness

from bikeops.monitoring.drift import Check
from bikeops.registry.registry import CHAMPION, Registry
from pipelines import flows
from pipelines.serve import deployments
from tests.registry_fixtures import NAME


@pytest.fixture(scope="module", autouse=True)
def prefect():
    # the default of 30 s is not enough on a busy computer
    with prefect_test_harness(server_startup_timeout=180):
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
    for flow in (flows.refresh_data, flows.train_challenger):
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


def test_monitoring_reports_the_status_of_every_model(stages, store, database_url, monkeypatch):
    assert flows.monitor() == {}  # no database configured
    monkeypatch.setenv("BIKEOPS_DATABASE_URL", database_url)
    checks = [
        Check(None, None, "bike-demand-1h", "1", "ok", 168),
        Check(None, None, "bike-demand-24h", "1", "degraded", 168),
    ]
    monkeypatch.setattr(flows, "check_all", lambda *args: checks)
    assert flows.monitor() == {"bike-demand-1h": "ok", "bike-demand-24h": "degraded"}
    assert stages == []  # it only looks: nothing is trained


def test_schedules_are_valid_and_cannot_overlap():
    planned = {d.flow_name: d for d in deployments()}
    assert set(planned) == set(flows.FLOWS)
    for d in planned.values():
        assert d.concurrency_limit == 1
        assert d.schedules[0].schedule.timezone == "Asia/Seoul"


@pytest.fixture
def dvc_repo(tmp_path, monkeypatch):
    """A small DVC project whose only stage copies a.txt, and fails if it is empty."""
    root = tmp_path / "with space"
    root.mkdir()
    subprocess.run([sys.executable, "-m", "dvc", "init", "-q", "--no-scm"], cwd=root, check=True)
    (root / "a.txt").write_text("one")
    (root / "dvc.yaml").write_text(
        "stages:\n  copy:\n    cmd: test -s a.txt && cp a.txt b.txt\n"
        "    deps: [a.txt]\n    outs: [b.txt]\n"
    )
    monkeypatch.setattr(flows, "ROOT", root)
    monkeypatch.setattr(flows, "get_run_logger", lambda: logging.getLogger("test"))
    return root


def test_run_stage_reports_work_and_failure(dvc_repo):
    assert flows.run_stage("copy") is True
    assert flows.run_stage("copy") is False  # nothing changed
    (dvc_repo / "a.txt").write_text("")
    with pytest.raises(flows.StageFailed, match="failed to reproduce 'copy'"):
        flows.run_stage("copy")
