"""Why does the day-ahead model forecast what it does? SHAP values, calculated by XGBoost."""

import matplotlib

matplotlib.use("Agg")  # draw into a file, open no window
import matplotlib.pyplot as plt
import pandas as pd
import xgboost as xgb

from bikeops.config import ROOT, load_params
from bikeops.features import build_features
from bikeops.inference.champions import load_exported
from bikeops.training.split import split_points
from bikeops.training.train import load_processed

params = load_params()
df = load_processed(params).set_index("timestamp", drop=False)
champion = load_exported(ROOT / params["serving"]["champions_dir"])[24]
booster = champion.model.unwrap_python_model().model.get_booster()

# the test period, open hours only: the same hours as in the README
split = params["split"]
_, first = split_points(len(df), split["train"], split["validation"])
x = build_features(df, champion.config).iloc[first:]
x = x[df["is_functioning_day"].iloc[first:]]

# one column per feature, in bikes; the last column is the starting point, the same for all hours
values = booster.predict(xgb.DMatrix(x), pred_contribs=True)
shap = pd.DataFrame(values, index=x.index, columns=[*x.columns, "start"])
start = shap.pop("start").iloc[0]

# the parts must add up to the forecast
gap = (start + shap.sum(axis=1) - booster.predict(xgb.DMatrix(x))).abs().max()
print(f"{len(x)} hours, largest gap between the parts and the forecast: {gap:.3f} bikes\n")

importance = shap.abs().mean().sort_values(ascending=False)
print("average effect, in bikes\n" + importance.head(10).round(0).to_string())

hour = pd.Timestamp("2018-10-26 18:00")
parts = shap.loc[hour].sort_values(key=abs, ascending=False).head(6)
print(f"\n{hour}: start {start:.0f}, forecast {start + shap.loc[hour].sum():.0f}, ", end="")
print(f"actual {df.loc[hour, 'rented_bike_count']}")
for name, effect in parts.items():
    print(f"  {name} = {x.loc[hour, name]:g}: {effect:+.0f}")

top = importance.head(10).sort_values()
figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
bars = axis.barh(top.index, top, color="#2a78d6", height=0.6)
axis.bar_label(bars, fmt="%.0f", padding=4)
axis.set_title("What moves the day-ahead forecast most", loc="left")
axis.set_xlabel("average effect on the forecast, in bikes per hour")
axis.spines[["top", "right", "left"]].set_visible(False)
axis.tick_params(left=False)
figure.savefig(ROOT / "docs/images/shap.png", dpi=150)
print("\nsaved docs/images/shap.png")
