from typing import Any

from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

MODEL_NAMES = ["ridge", "random_forest", "xgboost"]


def make_model(name: str, seed: int, n_jobs: int, **params: Any):
    if name == "ridge":
        # a linear model cannot use hour and weekday as plain numbers
        prepare = make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), ["hour", "weekday"]),
            remainder=make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
        )
        return make_pipeline(prepare, Ridge(**params))
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **params)
    if name == "xgboost":
        return XGBRegressor(random_state=seed, n_jobs=n_jobs, tree_method="hist", **params)
    raise ValueError(f"unknown model {name!r}")
