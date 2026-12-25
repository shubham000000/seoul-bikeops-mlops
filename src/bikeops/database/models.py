from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, Index, MetaData, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

UTC_TIME = DateTime(timezone=True)


class Base(DeclarativeBase):
    # fixed names, so that later migrations can refer to constraints
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


class PredictionRow(Base):
    """One forecast, with everything needed to explain it later."""

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("lower <= predicted AND predicted <= upper", name="interval_order"),
        Index(None, "model_name", "model_version", "forecast_time"),
    )

    prediction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UTC_TIME, server_default=func.now(), index=True)
    request_id: Mapped[str | None] = mapped_column(String(64))
    forecast_time: Mapped[datetime] = mapped_column(UTC_TIME, index=True)
    horizon_hours: Mapped[int]
    predicted: Mapped[float]
    lower: Mapped[float]
    upper: Mapped[float]
    model_name: Mapped[str] = mapped_column(String(100))
    model_version: Mapped[str] = mapped_column(String(20))
    is_holiday: Mapped[bool]
    weather: Mapped[dict[str, Any]] = mapped_column(JSONB)


class ActualRow(Base):
    """What really happened in one hour. Usually arrives after the forecast."""

    __tablename__ = "actuals"
    __table_args__ = (CheckConstraint("rentals >= 0", name="rentals_not_negative"),)

    time: Mapped[datetime] = mapped_column(UTC_TIME, primary_key=True)
    rentals: Mapped[int]
    is_functioning_day: Mapped[bool]
    recorded_at: Mapped[datetime] = mapped_column(
        UTC_TIME, server_default=func.now(), onupdate=func.now()
    )


class DriftCheckRow(Base):
    """One model version compared with its training period over one window."""

    __tablename__ = "drift_checks"

    model_name: Mapped[str] = mapped_column(String(100), primary_key=True)
    model_version: Mapped[str] = mapped_column(String(20), primary_key=True)
    window_end: Mapped[datetime] = mapped_column(UTC_TIME, primary_key=True)
    window_start: Mapped[datetime] = mapped_column(UTC_TIME)
    checked_at: Mapped[datetime] = mapped_column(UTC_TIME, server_default=func.now())
    status: Mapped[str] = mapped_column(String(20))
    hours: Mapped[int]
    scored_hours: Mapped[int]
    mae: Mapped[float | None]
    naive_mae: Mapped[float | None]
    columns: Mapped[dict[str, Any]] = mapped_column(JSONB)
