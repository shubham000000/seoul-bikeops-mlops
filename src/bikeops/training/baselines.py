"""Forecasts that need no training. A model is only useful if it beats the best of them."""

import pandas as pd

from bikeops.features.build import open_demand


def seasonal_naive(df: pd.DataFrame, period: int, horizon: int, max_periods: int = 8) -> pd.Series:
    """Demand one ``period`` earlier; if closed then, two periods earlier, and so on.

    The fallback gives the baseline a forecast for the hours after a closure, so it can be
    scored on exactly the same hours as the models.
    """
    demand = open_demand(df)
    first = -(-horizon // period)  # ceil: never use demand newer than the horizon allows
    forecast = demand.shift(first * period)
    for k in range(first + 1, first + max_periods):
        forecast = forecast.fillna(demand.shift(k * period))
    return forecast


def persistence(df: pd.DataFrame, horizon: int) -> pd.Series:
    """The latest demand known when the forecast is made."""
    return open_demand(df).ffill().shift(horizon)


def all_baselines(df: pd.DataFrame, horizon: int) -> dict[str, pd.Series]:
    return {
        "persistence": persistence(df, horizon),
        "naive_24h": seasonal_naive(df, 24, horizon),
        "naive_168h": seasonal_naive(df, 168, horizon),
    }
