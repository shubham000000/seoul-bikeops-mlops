import mlflow
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from bikeops.config import load_params
from bikeops.evaluation.intervals import RelativeInterval
from bikeops.inference.forecaster import DemandForecaster
from bikeops.registry import cli
from bikeops.registry.gates import Candidate, check
from bikeops.registry.registry import PromotionRefused, Registry, RegistryError

NAME = "bike-demand-24h"
LIMITS = load_params()["registry"]
TAGS = {"git_dirty": "false", "git_commit": "abcdef123", "data_sha256": "d1", "stage": "final"}


def report(mae: float, peak: float = 200.0, hours: int = 100) -> dict:
    return {
        "winner": "xgboost",
        "validation": {
            "naive_24h": {"mae": 200.0},
            "naive_168h": {"mae": 250.0},
            "ridge": {"mae": 90.0},
            "xgboost": {"mae": mae, "peak_mae": peak, "hours": hours},
        },
    }


def failed(challenger: Candidate, champion: Candidate | None = None) -> list[str]:
    return [g.name for g in check(challenger, champion, LIMITS) if not g.passed]


def test_first_model_only_has_to_beat_the_naive_baselines():
    assert failed(Candidate(report(179), TAGS)) == []
    assert failed(Candidate(report(181), TAGS)) == ["beats baseline"]


def test_uncommitted_code_cannot_be_promoted():
    assert failed(Candidate(report(100), {**TAGS, "git_dirty": "true"})) == ["traceable"]
    assert failed(Candidate(report(100), {})) == ["traceable"]


@pytest.mark.parametrize(
    ("challenger", "tags", "expected"),
    [
        (report(98), TAGS, []),
        (report(99.5), TAGS, ["beats champion"]),  # better, but by too little
        (report(100), TAGS, ["beats champion"]),  # the same model again
        (report(120), TAGS, ["beats champion"]),
        (report(90, peak=215), TAGS, ["peak hours"]),
        (report(90, hours=50), TAGS, ["comparable"]),
        (report(90), {**TAGS, "data_sha256": "d2"}, ["comparable"]),
    ],
)
def test_challenger_against_champion(challenger, tags, expected):
    champion = Candidate(report(100), TAGS)
    assert failed(Candidate(challenger, tags), champion) == expected


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """An empty MLflow database, created once because that takes seconds."""
    path = tmp_path_factory.mktemp("mlflow") / "empty.db"
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{path}")
    mlflow.search_experiments()
    mlflow.set_tracking_uri(before)
    return path


@pytest.fixture
def train(tmp_path, template, monkeypatch):
    """Returns a function that logs a finished training run, like the real one does."""
    database = tmp_path / "mlflow.db"
    database.write_bytes(template.read_bytes())
    uri, before = f"sqlite:///{database}", mlflow.get_tracking_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(NAME, artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(NAME)
    x = pd.DataFrame({"lag_24h": [100.0, 200.0, 300.0]})

    def log(mae: float, interval=(-0.2, 0.3)) -> str:
        model = DemandForecaster(
            LinearRegression().fit(x, x["lag_24h"]), RelativeInterval(*interval)
        )
        with mlflow.start_run() as run:
            mlflow.set_tags(TAGS)
            mlflow.log_dict(report(mae), "report.json")
            mlflow.pyfunc.log_model(
                name="model", python_model=model, input_example=x, pip_requirements=["pandas"]
            )
        return run.info.run_id

    yield log
    mlflow.set_tracking_uri(before)


def aliases(registry: Registry) -> dict[str, str]:
    return {alias: v.version for v, names in registry.versions() for alias in names}


def test_full_lifecycle(train):
    registry = Registry(NAME, LIMITS)
    with pytest.raises(RegistryError, match="train a model first"):
        registry.register_latest()

    first = train(100)
    assert registry.register_latest().run_id == first
    registry.promote()
    assert aliases(registry) == {"champion": 1}
    assert registry.register_latest().version == 1  # nothing new: no duplicate, no challenger
    assert aliases(registry) == {"champion": 1}

    train(120)  # a worse model
    registry.register_latest()
    with pytest.raises(PromotionRefused, match="beats champion"):
        registry.promote()
    assert aliases(registry) == {"champion": 1, "challenger": 2}

    train(80)  # a better one
    registry.register_latest()
    registry.promote()
    assert aliases(registry) == {"champion": 3, "previous": 1}

    restored, withdrawn = registry.rollback("errors doubled")
    assert (restored.version, withdrawn.version) == (1, 3)
    assert aliases(registry) == {"champion": 1}
    assert registry.versions()[0][0].tags["rollback_reason"] == "errors doubled"
    assert mlflow.pyfunc.load_model(f"models:/{NAME}@champion").metadata.run_id == first

    with pytest.raises(RegistryError, match="no previous"):
        registry.rollback("again")
    registry.register_latest()  # the newest run is the withdrawn one
    with pytest.raises(PromotionRefused, match="not rolled back"):
        registry.promote()


def test_a_model_that_cannot_predict_is_refused(train, tmp_path):
    registry = Registry(NAME, LIMITS)
    train(100, interval=(0.5, 0.1))  # the lower bound is above the forecast
    registry.register_latest()
    with pytest.raises(PromotionRefused, match="smoke test"):
        registry.promote()
    for file in (tmp_path / "artifacts").rglob("python_model.pkl"):
        file.unlink()
    _, gates = registry.evaluate()
    assert not gates[-1].passed
    assert aliases(registry) == {"challenger": 1}


def test_command_line(train, capsys):
    one = ["--horizon", "24"]
    assert cli.main(["promote", *one]) == 1
    assert "has no challenger" in capsys.readouterr().out
    train(100)
    assert cli.main(["register", *one]) == 0
    assert cli.main(["evaluate", *one]) == 0
    assert cli.main(["promote", *one]) == 0
    assert "PROMOTED: version 1" in capsys.readouterr().out
    train(130)
    cli.main(["register", *one])
    assert cli.main(["promote", *one]) == 1
    assert "REFUSED" in capsys.readouterr().out
    assert cli.main(["status", *one]) == 0
    assert "challenger" in capsys.readouterr().out
    assert cli.main(["rollback", *one, "--reason", "test"]) == 1
