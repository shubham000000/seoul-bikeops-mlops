"""Champion, challenger and previous versions of each model, kept as MLflow aliases.

One registered model per horizon. Whatever serves predictions loads ``models:/<name>@champion``,
so promotion and rollback only move an alias; no file is copied or rebuilt.
"""

from datetime import UTC, datetime
from typing import Any

import mlflow
import numpy as np
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from bikeops.registry.gates import Candidate, Gate, check

CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous"


class RegistryError(RuntimeError):
    pass


class PromotionRefused(RegistryError):
    def __init__(self, gates: list[Gate]):
        self.gates = gates
        super().__init__("failed: " + ", ".join(g.name for g in gates if not g.passed))


class Registry:
    """Uses the tracking server that is currently configured."""

    def __init__(self, name: str, limits: dict[str, float]):
        self.name = name  # also the name of the experiment the runs are in
        self.limits = limits
        self.client = mlflow.MlflowClient()

    def get(self, alias: str) -> ModelVersion | None:
        try:
            return self.client.get_model_version_by_alias(self.name, alias)
        except MlflowException:
            if not self.client.search_registered_models(f"name = '{self.name}'"):
                return None
            aliases = self.client.get_registered_model(self.name).aliases
            if alias in aliases:
                raise  # it exists, so this was a real failure
            return None

    def require(self, alias: str) -> ModelVersion:
        version = self.get(alias)
        if version is None:
            raise RegistryError(f"{self.name} has no {alias}")
        return version

    def register_latest(self) -> ModelVersion:
        """Make the newest finished training run the challenger."""
        runs = mlflow.search_runs(
            experiment_names=[self.name],
            filter_string="tags.stage = 'final' and attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
            output_format="list",
        )
        if not runs:
            raise RegistryError(f"no finished training run in {self.name}; train a model first")
        run_id = runs[0].info.run_id
        known = self.client.search_model_versions(f"name = '{self.name}' and run_id = '{run_id}'")
        version = known[0] if known else mlflow.register_model(f"runs:/{run_id}/model", self.name)
        champion = self.get(CHAMPION)
        if champion is None or champion.version != version.version:
            self.client.set_registered_model_alias(self.name, CHALLENGER, version.version)
        return self.client.get_model_version(self.name, version.version)

    def evaluate(self) -> tuple[ModelVersion, list[Gate]]:
        """Run every gate on the challenger. Changes nothing except a tag with the outcome."""
        challenger, champion = self.require(CHALLENGER), self.get(CHAMPION)
        gates = check(
            self._candidate(challenger),
            self._candidate(champion) if champion else None,
            self.limits,
        )
        rolled_back = challenger.tags.get("rolled_back_at")
        gates.append(
            Gate("not rolled back", not rolled_back, f"rolled back {rolled_back or 'never'}")
        )
        gates.append(self._smoke_test(challenger))
        passed = all(g.passed for g in gates)
        self._tag(challenger, gates="passed" if passed else "failed")
        return challenger, gates

    def promote(self) -> tuple[ModelVersion, list[Gate]]:
        """Make the challenger champion, or raise ``PromotionRefused`` and change no alias."""
        challenger, gates = self.evaluate()
        if not all(g.passed for g in gates):
            raise PromotionRefused(gates)
        champion = self.get(CHAMPION)
        # the way back is saved before the champion moves
        if champion:
            self._alias(PREVIOUS, champion)
        self._alias(CHAMPION, challenger)
        self.client.delete_registered_model_alias(self.name, CHALLENGER)
        self._tag(challenger, promoted_at=_now())
        return challenger, gates

    def rollback(self, reason: str) -> tuple[ModelVersion, ModelVersion]:
        """Restore the previous champion. Returns (restored, withdrawn)."""
        withdrawn, restored = self.require(CHAMPION), self.require(PREVIOUS)
        smoke = self._smoke_test(restored)
        if not smoke.passed:
            raise RegistryError(f"version {restored.version} cannot be restored: {smoke.detail}")
        self._alias(CHAMPION, restored)
        # otherwise a second rollback would bring the withdrawn version back
        self.client.delete_registered_model_alias(self.name, PREVIOUS)
        self._tag(withdrawn, rolled_back_at=_now(), rollback_reason=reason)
        return restored, withdrawn

    def versions(self) -> list[tuple[ModelVersion, list[str]]]:
        """Every version, newest first, with its aliases."""
        found = self.client.search_model_versions(f"name = '{self.name}'")
        aliases: dict[str, list[str]] = {}
        if found:
            for alias, number in self.client.get_registered_model(self.name).aliases.items():
                aliases.setdefault(str(number), []).append(alias)
        ordered = sorted(found, key=lambda v: int(v.version), reverse=True)
        return [(v, aliases.get(str(v.version), [])) for v in ordered]

    def _alias(self, alias: str, version: ModelVersion) -> None:
        self.client.set_registered_model_alias(self.name, alias, version.version)

    def _tag(self, version: ModelVersion, **tags: str) -> None:
        for key, value in tags.items():
            self.client.set_model_version_tag(self.name, version.version, key, value)

    def _candidate(self, version: ModelVersion) -> Candidate:
        report: dict[str, Any] = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/report.json")
        return Candidate(report, self.client.get_run(version.run_id).data.tags)

    def _smoke_test(self, version: ModelVersion) -> Gate:
        """The stored model must load and give sane forecasts on its own example."""
        try:
            model = mlflow.pyfunc.load_model(f"models:/{self.name}/{version.version}")
            out = model.predict(model.input_example)
            sane = (
                len(out) > 0
                and bool(np.isfinite(out.to_numpy()).all())
                and bool((out["low"] >= 0).all())
                and bool(out["forecast"].between(out["low"], out["high"]).all())
            )
        except Exception as exc:  # any failure at all means it cannot serve
            return Gate("smoke test", False, f"{type(exc).__name__}: {str(exc)[:100]}")
        return Gate("smoke test", sane, f"{len(out)} forecasts, " + ("sane" if sane else "invalid"))


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
