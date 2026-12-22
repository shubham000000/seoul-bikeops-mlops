"""Time-ordered splits. Nothing is ever shuffled."""

from collections.abc import Iterator

import numpy as np


def split_points(n: int, train: float, validation: float) -> tuple[int, int]:
    """Row positions where validation and test start."""
    return int(n * train), int(n * (train + validation))


def walk_forward(
    end: int, folds: int, fold_hours: int, gap: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds that cover the last ``folds * fold_hours`` rows before ``end``.

    ``gap`` rows before each fold are left out of training: when the fold's first forecast is
    made, ``horizon`` hours ahead, the demand of those rows is not known yet.
    """
    first = end - folds * fold_hours
    if first - gap <= 0:
        raise ValueError("not enough rows before the first fold")
    for start in range(first, end, fold_hours):
        yield np.arange(0, start - gap), np.arange(start, start + fold_hours)
