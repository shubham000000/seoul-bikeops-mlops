"""Decide whether a newly trained model should replace the one in use."""


def should_replace(old_mae: float, new_mae: float, min_gain: float) -> bool:
    """Both errors must come from the same hours, which neither model was trained on."""
    gain = 1 - new_mae / old_mae
    return gain >= min_gain
