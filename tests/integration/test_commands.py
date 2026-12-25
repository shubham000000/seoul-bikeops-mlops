"""The commands behind `make`, run as a user would, on small data."""

import json
import subprocess
import sys

import joblib
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings
from bikeops.config import load_params
from bikeops.database import actuals
from bikeops.inference import champions
from bikeops.registry.registry import Registry
from bikeops.training import train as training
from bikeops.validation import run as validation
from tests.conftest import ROOT, hourly_rows, write_csv
from tests.registry_fixtures import NAME


@pytest.fixture
def params(tmp_path) -> dict:
    """Small models, and every path inside a temporary folder."""
    p = load_params()
    raw = write_csv(tmp_path / "raw.csv", rows=hourly_rows(24 * 30))
    p["data"] |= {
        "raw_path": str(raw),
        "processed_path": str(tmp_path / "processed.csv"),
        "quarantine_dir": str(tmp_path / "quarantine"),
    }
    p["forecast"]["horizons_hours"] = [24]
    p["serving"]["champions_dir"] = str(tmp_path / "champions")
    t = p["training"]
    t["walk_forward"] = {"folds": 2, "fold_hours": 48}
    t["xgboost_grid"] = {"max_depth": [2, 3]}
    t["models"]["xgboost"]["n_estimators"] = 20
    t["models"]["random_forest"]["n_estimators"] = 5
    return p


@pytest.fixture
def commands(params, monkeypatch):
    for module in (validation, training, champions, actuals):
        monkeypatch.setattr(module, "load_params", lambda: params)
    return params


def test_validate_command(commands, capsys, tmp_path):
    assert validation.main([]) == 0
    good = (tmp_path / "processed.csv").read_bytes()
    assert "OK: 720 hourly rows" in capsys.readouterr().out

    rows = hourly_rows(24 * 30)
    rows[100] = rows[100].replace(",37,", ",137,")  # humidity
    del rows[200:203]
    write_csv(tmp_path / "raw.csv", rows=rows)
    assert validation.main([]) == 1
    err = capsys.readouterr().err
    assert "humidity_pct" in err and "gap or disorder" in err
    assert (tmp_path / "processed.csv").read_bytes() == good
    (report,) = (tmp_path / "quarantine").glob("*/report.json")
    assert len(json.loads(report.read_text())["errors"]) == 2


def test_train_register_promote_export_serve(commands, tmp_path, template, monkeypatch, capsys):
    """The whole path from a raw file to an answer, without containers."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    (tmp_path / "mlflow.db").write_bytes(template.read_bytes())
    assert validation.main([]) == 0
    training.main(out=tmp_path)
    artifact = joblib.load(tmp_path / "models" / "model_24h.joblib")
    report = json.loads((tmp_path / "reports" / "metrics_24h.json").read_text())
    assert artifact["feature_config"].horizon == 24
    assert report["winner"] in report["test"]

    # `make export` before anything was approved
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    assert champions.main() == 1
    assert "make promote" in capsys.readouterr().err

    # the gates depend on real scores and a clean repository; they have their own tests
    registry = Registry(NAME, {})
    version = registry.register_latest()
    registry._alias("champion", version)
    assert champions.main() == 0
    assert "exported bike-demand-24h version 1" in capsys.readouterr().out

    monkeypatch.setattr("api.main.load_params", lambda: commands)
    folder = tmp_path / "champions"
    with TestClient(create_app(settings=Settings(champions_dir=folder))) as client:
        assert client.get("/health/ready").status_code == 200
        hours = client.get("/api/v1/model").json()["models"]
        assert [m["horizon_hours"] for m in hours] == [24]


def test_actuals_command_needs_a_database(commands, monkeypatch, capsys):
    monkeypatch.delenv("BIKEOPS_DATABASE_URL", raising=False)
    assert actuals.main() == 1
    assert "not set" in capsys.readouterr().err


def test_actuals_command(commands, monkeypatch, store, database_url, capsys):
    validation.main([])
    monkeypatch.setenv("BIKEOPS_DATABASE_URL", database_url)
    assert actuals.main() == 0
    assert "720 hours" in capsys.readouterr().out
    with store.engine.connect() as c:
        assert c.exec_driver_sql("SELECT count(*) FROM actuals").scalar() == 720


@pytest.mark.parametrize("damage", ["missing folder", "missing index", "damaged model"])
def test_api_starts_when_the_exported_models_are_unusable(
    commands, tmp_path, damage, monkeypatch, capsys
):
    validation.main([])
    monkeypatch.setattr("api.main.load_params", lambda: commands)
    folder = tmp_path / "champions"
    if damage != "missing folder":
        folder.mkdir()
    if damage == "damaged model":
        (folder / "champions.json").write_text('{"24": {"folder": "gone", "config": {}}}')
    with TestClient(create_app(settings=Settings(champions_dir=folder))) as client:
        assert client.get("/health/live").status_code == 200
        assert "models are not loaded" in client.get("/health/ready").json()["error"]["message"]
    assert "models could not be loaded" in capsys.readouterr().err


def test_every_module_with_a_command_explains_itself():
    out = subprocess.run(
        [sys.executable, "-m", "bikeops.registry.cli", "--help"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout
    assert all(word in out for word in ("register", "evaluate", "promote", "rollback"))
