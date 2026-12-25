"""dvc.yaml must name everything a stage uses, or DVC would skip work that is out of date."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from bikeops.config import load_params
from tests.conftest import ROOT

STAGES = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]


@pytest.mark.parametrize(
    ("module", "stage"),
    [
        # not download: its output is pinned by a checksum
        ("bikeops.validation.run", STAGES["validate"]),
        ("bikeops.training.train", STAGES["train"]["do"]),
    ],
)
def test_stage_depends_on_all_the_code_it_imports(module, stage):
    assert module in stage["cmd"]
    code = (
        f"import sys, {module}\n"
        "for name, m in list(sys.modules.items()):\n"
        "    if name.startswith('bikeops') and m.__file__: print('FILE', m.__file__)"
    )
    env = {"PYTHONPATH": str(ROOT / "src"), "MLFLOW_DISABLE_TELEMETRY": "true"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    ).stdout
    used = {line.removeprefix("FILE ") for line in out.splitlines() if line.startswith("FILE ")}
    used.discard(str(ROOT / "src/bikeops/__init__.py"))  # only the version number
    deps = [ROOT / d for d in stage["deps"]]
    missing = {
        path
        for path in map(Path, used)
        if path.read_text(encoding="utf-8").strip()
        and not any(path == d or d in path.parents for d in deps)
    }
    assert used and not missing


def test_training_stage_tracks_every_parameter_section():
    tracked = set(STAGES["train"]["do"]["params"])
    # the horizons are part of the command itself; the registry and the API act after training
    assert tracked == set(load_params()) - {
        "forecast",
        "registry",
        "serving",
        "orchestration",
        "replay",
        "monitoring",
    }


def test_a_rejected_batch_cannot_delete_the_last_good_table():
    (out,) = STAGES["validate"]["outs"]
    assert next(iter(out.values()))["persist"] is True
