"""Prediction intervals from held-out errors (split conformal)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# errors grow with demand, so they are measured relative to the forecast, but never relative
# to less than this many bikes
FLOOR = 50.0


@dataclass(frozen=True)
class RelativeInterval:
    lower: float
    upper: float

    @classmethod
    def fit(cls, y: pd.Series, forecast: pd.Series, coverage: float) -> "RelativeInterval":
        """``y`` must be hours the model was not trained on."""
        errors = (y - forecast) / np.maximum(forecast, FLOOR)
        tail = (1 - coverage) / 2
        return cls(float(errors.quantile(tail)), float(errors.quantile(1 - tail)))

    def apply(self, forecast: pd.Series) -> tuple[pd.Series, pd.Series]:
        scale = np.maximum(forecast, FLOOR)
        return (forecast + self.lower * scale).clip(lower=0), forecast + self.upper * scale
