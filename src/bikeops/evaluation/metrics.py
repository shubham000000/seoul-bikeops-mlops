import numpy as np
import pandas as pd


def regression_metrics(
    y: pd.Series, forecast: pd.Series, timestamp: pd.Series, peak_hours: list[int]
) -> dict[str, float]:
    """Error metrics in bikes per hour, except WAPE and R2, which are ratios."""
    if forecast.isna().any():
        raise ValueError("forecast has missing values; every model must score the same hours")
    err = (y - forecast).abs()
    weekend = timestamp.dt.dayofweek >= 5
    return {
        "mae": float(err.mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "wape": float(err.sum() / y.sum()),
        "r2": float(1 - (err**2).sum() / ((y - y.mean()) ** 2).sum()),
        "peak_mae": float(err[timestamp.dt.hour.isin(peak_hours)].mean()),
        "weekday_mae": float(err[~weekend].mean()),
        "weekend_mae": float(err[weekend].mean()),
        "hours": len(y),
    }
