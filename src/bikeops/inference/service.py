"""Everything the API does, without any HTTP."""

import logging
from dataclasses import dataclass

import pandas as pd

from bikeops.inference.champions import Champion, load_champion
from bikeops.inference.history import HOUR, History

log = logging.getLogger("bikeops.api")


class NotReady(RuntimeError):
    """A model or the history is not loaded."""


@dataclass(frozen=True)
class Query:
    time: pd.Timestamp  # Seoul time, without a time zone, like the dataset
    horizon: int
    weather: dict[str, float]
    is_holiday: bool


@dataclass(frozen=True)
class Forecast:
    query: Query
    predicted: float
    lower: float
    upper: float
    champion: Champion


class ForecastService:
    def __init__(
        self, history: History | None = None, champions: dict[int, Champion] | None = None
    ):
        self.history = history
        self.champions = champions or {}

    def load_models(self, experiment: str, horizons: list[int]) -> None:
        """Load all champions, then switch to them at once; on failure the old ones stay."""
        self.champions = {h: load_champion(experiment, h) for h in horizons}
        log.info(
            "models loaded",
            extra={"fields": {c.name: c.version for c in self.champions.values()}},
        )

    def problems(self) -> list[str]:
        found = [] if self.history else ["history is not loaded"]
        return found if self.champions else [*found, "models are not loaded"]

    def forecast(self, queries: list[Query]) -> list[Forecast]:
        champions = self.champions  # one consistent set, even if a reload happens meanwhile
        if self.history is None or not champions:
            raise NotReady("; ".join(self.problems()))
        results: dict[int, Forecast] = {}
        for horizon in {q.horizon for q in queries}:
            champion = champions[horizon]
            group = [(i, q) for i, q in enumerate(queries) if q.horizon == horizon]
            rows = [
                self.history.features(q.time, champion.config, q.weather, q.is_holiday)
                for _, q in group
            ]
            out = champion.predict(pd.concat(rows, ignore_index=True))
            for (i, q), p in zip(group, out.itertuples(index=False), strict=True):
                results[i] = Forecast(q, p.forecast, p.low, p.high, champion)
        return [results[i] for i in range(len(queries))]

    def next_day(self, made_at: pd.Timestamp | None = None) -> tuple[pd.Timestamp, list[Forecast]]:
        """The 24 hours after ``made_at``, with recorded weather standing in for a forecast.

        The first hour uses the 1 h model. The 24 h model serves the rest: it only needs demand
        from a day before each hour, which is known for all of them.
        """
        if self.history is None:
            raise NotReady("; ".join(self.problems()))
        made_at = made_at if made_at is not None else self.history.last - 24 * HOUR
        queries = [
            Query(
                made_at + k * HOUR, 1 if k == 1 else 24, *self.history.recorded(made_at + k * HOUR)
            )
            for k in range(1, 25)
        ]
        return made_at, self.forecast(queries)
