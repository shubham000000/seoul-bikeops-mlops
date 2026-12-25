"""Write forecasts and actual demand to PostgreSQL, and compare them."""

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import Engine, create_engine, delete, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from bikeops.database.models import ActualRow, DriftCheckRow, PredictionRow

CHUNK = 1000


@dataclass(frozen=True)
class Performance:
    model_name: str
    model_version: str
    hours: int
    mae: float
    bias: float
    interval_coverage: float


class PredictionStore:
    def __init__(self, engine: Engine):
        self.engine = engine

    @classmethod
    def connect(cls, url: str) -> "PredictionStore":
        """Opens no connection yet, so the API can start while the database is down."""
        return cls(
            create_engine(
                url,
                pool_size=5,
                max_overflow=5,
                pool_timeout=3,
                pool_pre_ping=True,  # replaces connections that died with a database restart
                connect_args={"connect_timeout": 3, "options": "-c statement_timeout=5000"},
            )
        )

    def ping(self) -> None:
        with self.engine.connect() as connection:
            connection.execute(text("SELECT 1"))

    def close(self) -> None:
        self.engine.dispose()

    def save_predictions(self, rows: list[dict[str, Any]]) -> None:
        """All or nothing. Saving the same prediction twice has no effect."""
        with self.engine.begin() as connection:
            connection.execute(insert(PredictionRow).on_conflict_do_nothing(), rows)

    def save_actuals(self, rows: list[dict[str, Any]]) -> None:
        """Insert, or correct hours that are already there."""
        with self.engine.begin() as connection:
            for start in range(0, len(rows), CHUNK):
                statement = insert(ActualRow).values(rows[start : start + CHUNK])
                new = statement.excluded
                connection.execute(
                    statement.on_conflict_do_update(
                        index_elements=[ActualRow.time],
                        set_={
                            "rentals": new.rentals,
                            "is_functioning_day": new.is_functioning_day,
                            "recorded_at": func.now(),
                        },
                    )
                )

    def last_actual(self) -> datetime | None:
        """The newest hour whose demand is known."""
        with self.engine.connect() as connection:
            return connection.scalar(select(func.max(ActualRow.time)))

    def forget_since(self, start: datetime) -> None:
        """Delete forecasts for, demand in and checks of all hours from ``start`` on."""
        with self.engine.begin() as connection:
            connection.execute(delete(PredictionRow).where(PredictionRow.forecast_time >= start))
            connection.execute(delete(ActualRow).where(ActualRow.time >= start))
            connection.execute(delete(DriftCheckRow).where(DriftCheckRow.window_end >= start))

    def forecasts_between(self, start: datetime, end: datetime) -> list[PredictionRow]:
        """The latest forecast of every model version for every hour, both ends included."""
        p = PredictionRow
        query = (
            select(p)
            .distinct(p.model_name, p.model_version, p.forecast_time)
            .where(p.forecast_time.between(start, end))
            .order_by(p.model_name, p.model_version, p.forecast_time, p.created_at.desc())
        )
        with Session(self.engine) as session:
            return list(session.scalars(query))

    def actuals_between(self, start: datetime, end: datetime) -> list[ActualRow]:
        query = select(ActualRow).where(ActualRow.time.between(start, end)).order_by(ActualRow.time)
        with Session(self.engine) as session:
            return list(session.scalars(query))

    def save_checks(self, checks: list[Any]) -> None:
        """Checking the same window again replaces the earlier result."""
        if not checks:
            return
        statement = insert(DriftCheckRow).values([asdict(c) for c in checks])
        keys = [c.name for c in DriftCheckRow.__table__.primary_key]
        changes = {name: statement.excluded[name] for name in asdict(checks[0]) if name not in keys}
        with self.engine.begin() as connection:
            connection.execute(
                statement.on_conflict_do_update(
                    index_elements=keys, set_={**changes, "checked_at": func.now()}
                )
            )

    def latest_checks(self) -> list[DriftCheckRow]:
        """The checks of the newest window."""
        c = DriftCheckRow
        newest = select(func.max(c.window_end)).scalar_subquery()
        query = select(c).where(c.window_end == newest).order_by(c.model_name, c.model_version)
        with Session(self.engine) as session:
            return list(session.scalars(query))

    def recent(self, limit: int) -> list[tuple[PredictionRow, int | None]]:
        """Newest forecasts first, each with the actual demand if it is known."""
        query = (
            select(PredictionRow, ActualRow.rentals)
            .outerjoin(ActualRow, ActualRow.time == PredictionRow.forecast_time)
            .order_by(PredictionRow.created_at.desc(), PredictionRow.forecast_time.desc())
            .limit(limit)
        )
        with Session(self.engine) as session:
            return [(row, actual) for row, actual in session.execute(query)]

    def performance(self, since: datetime | None = None) -> list[Performance]:
        """Error per model version over the hours whose actual demand is known.

        If an hour was forecast several times by one version, only its latest forecast counts;
        otherwise an hour that is requested often would dominate the average. Closed hours are
        left out, as in training.
        """
        p, a = PredictionRow, ActualRow
        latest = (
            select(p)
            .distinct(p.model_name, p.model_version, p.forecast_time)
            .order_by(p.model_name, p.model_version, p.forecast_time, p.created_at.desc())
        )
        if since is not None:
            latest = latest.where(p.forecast_time >= since)
        f = latest.subquery()
        error = f.c.predicted - a.rentals
        inside = a.rentals.between(f.c.lower, f.c.upper)
        query = (
            select(
                f.c.model_name,
                f.c.model_version,
                func.count(),
                func.avg(func.abs(error)),
                func.avg(error),
                func.count().filter(inside) * 1.0 / func.count(),
            )
            .join(a, a.time == f.c.forecast_time)
            .where(a.is_functioning_day)
            .group_by(f.c.model_name, f.c.model_version)
            .order_by(f.c.model_name, f.c.model_version)
        )
        with self.engine.connect() as connection:
            return [
                Performance(name, version, hours, float(mae), float(bias), float(coverage))
                for name, version, hours, mae, bias, coverage in connection.execute(query)
            ]
