from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from api.dependencies import Store
from api.schemas import (
    SEOUL,
    HistoryResponse,
    Interval,
    ModelPerformance,
    PerformanceResponse,
    SavedPrediction,
    SeoulHour,
)
from bikeops.database.store import PredictionStore

router = APIRouter(prefix="/api/v1", tags=["history"])


def required(store: PredictionStore | None) -> PredictionStore:
    if store is None:
        raise HTTPException(503, "no database is configured, so predictions are not saved")
    return store


@router.get("/predictions")
def saved_predictions(
    store: Store, limit: Annotated[int, Query(ge=1, le=500)] = 50
) -> HistoryResponse:
    """The newest saved forecasts, next to what really happened if that is known."""
    return HistoryResponse(
        predictions=[
            SavedPrediction(
                prediction_id=p.prediction_id,
                created_at=p.created_at,
                forecast_time=p.forecast_time.astimezone(SEOUL),
                horizon_hours=p.horizon_hours,
                predicted_rentals=round(p.predicted),
                prediction_interval=Interval(lower=round(p.lower), upper=round(p.upper)),
                model_name=p.model_name,
                model_version=p.model_version,
                actual_rentals=actual,
            )
            for p, actual in required(store).recent(limit)
        ]
    )


@router.get("/performance")
def performance(
    store: Store,
    since: Annotated[SeoulHour | None, Query(description="First forecast hour to count.")] = None,
) -> PerformanceResponse:
    """How far the saved forecasts were from the actual demand, per model version."""
    return PerformanceResponse(
        models=[
            ModelPerformance(
                model_name=m.model_name,
                model_version=m.model_version,
                hours=m.hours,
                mae=round(m.mae, 1),
                bias=round(m.bias, 1),
                interval_coverage=round(m.interval_coverage, 3),
            )
            for m in required(store).performance(since)
        ]
    )
