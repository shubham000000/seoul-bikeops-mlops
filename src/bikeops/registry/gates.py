"""The rules a challenger must pass before it may serve predictions.

They use validation scores only. Promoting by test score would, over many promotions, turn the
test period into a second validation period and make its results too optimistic.
"""

from dataclasses import dataclass
from typing import Any

from bikeops.training.models import MODEL_NAMES


@dataclass(frozen=True)
class Candidate:
    """What the gates need to know about one model version."""

    report: dict[str, Any]
    tags: dict[str, str]

    @property
    def scores(self) -> dict[str, float]:
        return self.report["validation"][self.report["winner"]]

    @property
    def best_baseline_mae(self) -> float:
        return min(
            s["mae"] for name, s in self.report["validation"].items() if name not in MODEL_NAMES
        )


@dataclass(frozen=True)
class Gate:
    name: str
    passed: bool
    detail: str


def check(
    challenger: Candidate, champion: Candidate | None, limits: dict[str, float]
) -> list[Gate]:
    """Compare with the baselines, and with the champion if there is one."""
    mae, baseline = challenger.scores["mae"], challenger.best_baseline_mae
    gain = 1 - mae / baseline
    gates = [
        Gate(
            "traceable",
            challenger.tags.get("git_dirty") == "false",
            f"commit {challenger.tags.get('git_commit', 'unknown')[:7]}, "
            f"uncommitted changes: {challenger.tags.get('git_dirty', 'unknown')}",
        ),
        Gate(
            "beats baseline",
            gain >= limits["min_baseline_improvement"],
            f"MAE {mae:.1f} vs {baseline:.1f} ({gain:+.1%} better, "
            f"needs {limits['min_baseline_improvement']:.0%})",
        ),
    ]
    if champion is None:
        return gates

    same_data = (
        challenger.tags.get("data_sha256") == champion.tags.get("data_sha256")
        and challenger.scores["hours"] == champion.scores["hours"]
    )
    gates.append(
        Gate("comparable", same_data, "scored on the same data" if same_data else "different data")
    )
    old = champion.scores
    gain = 1 - mae / old["mae"]
    gates.append(
        Gate(
            "beats champion",
            gain >= limits["min_champion_improvement"],
            f"MAE {mae:.1f} vs {old['mae']:.1f} ({gain:+.1%} better, "
            f"needs {limits['min_champion_improvement']:.0%})",
        )
    )
    loss = challenger.scores["peak_mae"] / old["peak_mae"] - 1
    gates.append(
        Gate(
            "peak hours",
            loss <= limits["max_peak_regression"],
            f"peak MAE {challenger.scores['peak_mae']:.1f} vs {old['peak_mae']:.1f} "
            f"({loss:+.1%}, may rise {limits['max_peak_regression']:.0%})",
        )
    )
    return gates
