import pytest

from bikeops.registry.comparison import should_replace


@pytest.mark.parametrize(
    ("old_mae", "new_mae", "expected"),
    [
        (200, 180, True),  # 10% better
        (200, 199, False),  # better, but by less than 1%
        (200, 200, False),  # the same
        (200, 220, False),  # worse
    ],
)
def test_only_a_clearly_better_model_replaces_the_old_one(old_mae, new_mae, expected):
    assert should_replace(old_mae, new_mae, min_gain=0.01) is expected
