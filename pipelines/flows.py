"""What runs automatically: refresh the data, train, and prepare a challenger.

DVC decides whether a step has anything to do; Prefect decides when it runs, retries what may
work the second time, and records what happened. Promotion is left to a person.
"""

import os
import subprocess
import sys
from collections import deque
from typing import Any

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact

from bikeops.config import ROOT, load_params
from bikeops.database.actuals import known_actual_rows
from bikeops.database.store import PredictionStore
from bikeops.registry.gates import Gate
from bikeops.registry.registry import CHALLENGER, Registry
from bikeops.training.tracking import configure
from bikeops.training.train import load_processed
from pipelines.monitor import check_all, describe


class StageFailed(RuntimeError):
    pass


def run_stage(stage: str) -> bool:
    """Bring one DVC stage up to date. Returns whether anything had to run."""
    logger = get_run_logger()
    python_dir = os.path.dirname(sys.executable)  # the stages call `python` and `dvc`
    env = {**os.environ, "PATH": python_dir + os.pathsep + os.environ.get("PATH", "")}
    last: deque[str] = deque(maxlen=15)
    ran = False
    with subprocess.Popen(
        [sys.executable, "-m", "dvc", "repro", stage],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        for line in map(str.rstrip, process.stdout):
            if line:
                logger.info(line)
                last.append(line)
                ran |= line.startswith("Running stage")
    if process.returncode:
        raise StageFailed(f"stage {stage} failed:\n" + "\n".join(last))
    return ran


@task(retries=3, retry_delay_seconds=[10, 60, 300])
def download() -> bool:
    """Retried: the source or the network may be down for a moment."""
    return run_stage("download")


@task
def validate() -> bool:
    """Not retried: bad data stays bad. The batch is in data/quarantine/ with a report."""
    return run_stage("validate")


@task(retries=2, retry_delay_seconds=[5, 30])
def save_actuals() -> int:
    """Write the actual demand to the database, if one is configured."""
    url = os.environ.get("BIKEOPS_DATABASE_URL")
    if not url:
        get_run_logger().warning("BIKEOPS_DATABASE_URL is not set; actual demand not saved")
        return 0
    rows = known_actual_rows(load_params())
    store = PredictionStore.connect(url)
    try:
        store.save_actuals(rows)
    finally:
        store.close()
    return len(rows)


@task(task_run_name="train-{horizon}h")
def train(horizon: int) -> bool:
    return run_stage(f"train@{horizon}")


@task(task_run_name="challenger-{horizon}h")
def prepare_challenger(horizon: int) -> dict[str, Any]:
    """Register the newest model and run the quality gates. Never promotes."""
    params = load_params()
    configure(params)
    name = f"{params['tracking']['experiment']}-{horizon}h"
    registry = Registry(name, params["registry"])
    registry.register_latest()
    if registry.get(CHALLENGER) is None:
        get_run_logger().info("%s: the newest model is already the champion", name)
        return {"model": name, "outcome": "no new model"}
    version, gates = registry.evaluate()
    passed = all(g.passed for g in gates)
    create_markdown_artifact(
        key=name, markdown=gate_report(name, version.version, gates), description="Quality gates"
    )
    return {
        "model": name,
        "version": str(version.version),
        "outcome": "ready for approval" if passed else "refused",
        "failed_gates": [g.name for g in gates if not g.passed],
    }


def gate_report(name: str, version: str, gates: list[Gate]) -> str:
    rows = "\n".join(f"| {'✅' if g.passed else '❌'} | {g.name} | {g.detail} |" for g in gates)
    if all(g.passed for g in gates):
        verdict = "Passed. A person decides: run `make promote`, then `make deploy`."
    else:
        verdict = "Refused. The champion stays in place."
    return (
        f"# {name}, version {version}\n\n{verdict}\n\n| | Gate | Result |\n|---|---|---|\n{rows}\n"
    )


@flow(name="refresh-data")
def refresh_data() -> dict[str, Any]:
    """Download, validate, save what really happened."""
    download()
    changed = validate()
    return {"data_changed": changed, "actual_hours_saved": save_actuals()}


@flow(name="train-challenger")
def train_challenger() -> list[dict[str, Any]]:
    """Train on validated data and put the result up for approval."""
    download()
    validate()
    horizons = load_params()["forecast"]["horizons_hours"]
    for horizon in horizons:  # one at a time: DVC locks the repository, and memory is limited
        train(horizon)
    results = [prepare_challenger(horizon) for horizon in horizons]
    for result in results:
        get_run_logger().info("%s: %s", result["model"], result["outcome"])
    return results


@task(retries=2, retry_delay_seconds=[5, 30])
def check_drift() -> dict[str, str]:
    logger = get_run_logger()
    url = os.environ.get("BIKEOPS_DATABASE_URL")
    if not url:
        logger.warning("BIKEOPS_DATABASE_URL is not set; nothing to check")
        return {}
    params = load_params()
    store = PredictionStore.connect(url)
    try:
        checks = check_all(store, load_processed(params), params)
    finally:
        store.close()
    for check in checks:
        level = "info" if check.status in ("ok", "not_enough_data") else "warning"
        getattr(logger, level)(describe(check))
    return {c.model_name: c.status for c in checks}


@flow(name="monitor")
def monitor() -> dict[str, str]:
    """Compare the last week with the training period. Reports only; changes no model."""
    return check_drift()


FLOWS = {"refresh-data": refresh_data, "train-challenger": train_challenger, "monitor": monitor}

if __name__ == "__main__":
    FLOWS[sys.argv[1]]()
