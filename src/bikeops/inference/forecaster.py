"""The unit that is tracked, registered and served: a model together with its interval."""

import mlflow.pyfunc
import numpy as np
import pandas as pd

from bikeops.evaluation.intervals import RelativeInterval


class DemandForecaster(mlflow.pyfunc.PythonModel):
    """Takes the output of ``build_features``; returns forecast, low and high per row.

    Loading it needs the ``bikeops`` package: MLflow stores a reference to this class, not a copy.
    """

    def __init__(self, model, interval: RelativeInterval):
        self.model = model
        self.interval = interval

    def predict(self, context, model_input, params=None):
        forecast = pd.Series(
            np.clip(self.model.predict(model_input), 0, None), index=model_input.index, dtype=float
        )
        low, high = self.interval.apply(forecast)
        return pd.DataFrame({"forecast": forecast, "low": low, "high": high})
