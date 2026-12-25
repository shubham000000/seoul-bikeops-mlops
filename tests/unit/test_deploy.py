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
