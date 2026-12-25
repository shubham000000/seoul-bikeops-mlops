import json

from pipelines import deploy as module
from pipelines.deploy import deploy


def test_a_working_model_stays():
    steps = []
    result = deploy(
        release=lambda: steps.append("release"),
        check=lambda: steps.append("check"),
        restore=lambda: steps.append("restore"),
    )
    assert result is True
    assert steps == ["release", "check"]


def test_a_broken_model_is_replaced_by_the_old_one():
    steps = []

    def failing_check():
        raise RuntimeError("no forecast")

    result = deploy(
        release=lambda: steps.append("release"),
        check=failing_check,
        restore=lambda: steps.append("restore"),
    )
    assert result is False
    assert steps == ["release", "restore"]


def test_only_the_model_that_changed_is_rolled_back(monkeypatch, tmp_path):
    champions = tmp_path / "champions.json"
    champions.write_text(json.dumps({"1": {"version": "1"}, "24": {"version": "1"}}))
    commands = []

    def fake_run(*command):
        commands.append(command[1:3])
        if command[1:] == ("release",) and len(commands) == 1:
            champions.write_text(json.dumps({"1": {"version": "1"}, "24": {"version": "2"}}))
        if "smoke_test" in command[1]:
            raise RuntimeError("no forecast")

    monkeypatch.setattr(module, "CHAMPIONS", champions)
    monkeypatch.setattr(module, "run", fake_run)
    assert module.main() == 1
    assert commands == [
        ("release",),
        ("scripts/smoke_test.py",),
        ("rollback", "HORIZON=24"),
        ("release",),
    ]
