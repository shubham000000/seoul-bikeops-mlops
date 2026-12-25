"""Does training again every week make the day-ahead forecasts better?"""

import pandas as pd

from bikeops.config import load_params
from bikeops.features import TARGET, FeatureConfig
from bikeops.registry.comparison import should_replace
from bikeops.training.models import make_model
from bikeops.training.train import Problem, load_processed

HORIZON = 24
WEEK = 24 * 7

params = load_params()
df = load_processed(params)
problem = Problem.build(
    df, FeatureConfig.from_params(params, HORIZON), params["evaluation"]["peak_hours"]
)
settings = params["training"]["models"]["xgboost"]

start = int(len(df) * 0.70)  # the validation period: 13 August ...
end = int(len(df) * 0.85)  # ... to 7 October. The test period after it stays untouched


def train_until(row):
    """Train on everything known when the first forecast of this week is made."""
    model = make_model("xgboost", 42, 2, **settings)
    return problem.fit(model, problem.rows(0, row - (HORIZON - 1)))


old_model = train_until(start)
results = []
for week in range(start, end - WEEK + 1, WEEK):
    hours = problem.rows(week, week + WEEK)
    actual = df[TARGET].iloc[hours]
    new_model = train_until(week)
    old = problem.predict(old_model, hours) - actual
    new = problem.predict(new_model, hours) - actual
    results.append(
        {
            "week": df["timestamp"].iloc[week].date(),
            "old_mae": old.abs().mean(),
            "new_mae": new.abs().mean(),
            "old_bias": old.mean(),
            "new_bias": new.mean(),
        }
    )

table = pd.DataFrame(results).set_index("week")
print(table.round(0).to_string())
print("\naverage\n" + table.mean().round(1).to_string())


def mae_of(model, week):
    hours = problem.rows(week, week + WEEK)
    return (problem.predict(model, hours) - df[TARGET].iloc[hours]).abs().mean()


print("\nreplace only after a test on the last week")
champion = old_model
scores = []
for week in range(start + WEEK, end - WEEK + 1, WEEK):
    last_week = week - WEEK
    challenger = train_until(last_week)
    old_mae = mae_of(champion, last_week)
    new_mae = mae_of(challenger, last_week)
    replaced = should_replace(old_mae, new_mae, min_gain=0.01)
    if replaced:
        champion = challenger
    scores.append(mae_of(champion, week))
    day = df["timestamp"].iloc[week].date()
    print(f"{day}  old {old_mae:.0f}  new {new_mae:.0f}  replaced: {replaced}")

print(f"\nnever replaced:        {table['old_mae'].iloc[1:].mean():.1f}")
print(f"always replaced:       {table['new_mae'].iloc[1:].mean():.1f}")
print(f"replaced after a test: {sum(scores) / len(scores):.1f}")
