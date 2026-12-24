import time
import uuid
from typing import Annotated

from fastapi import APIRouter, Query, Request

from api.dependencies import Service
from api.schemas import (
    SEOUL,
    BatchRequest,
    BatchResponse,
    ForecastResponse,
    Interval,
    Prediction,
    PredictRequest,
    PredictResponse,
    SeoulHour,
    to_dataset_time,
)
from bikeops.inference.service import Forecast

router = APIRouter(prefix="/api/v1", tags=["predictions"])


def render(forecast: Forecast, levels: dict[str, float]) -> Prediction:
    if forecast.predicted >= levels["high_from"]:
        level = "high"
    else:
        level = "medium" if forecast.predicted >= levels["medium_from"] else "low"
    return Prediction(
        prediction_id=f"pred_{uuid.uuid4().hex}",
        forecast_time=forecast.query.time.tz_localize(SEOUL).to_pydatetime(),
        horizon_hours=forecast.query.horizon,
        predicted_rentals=round(forecast.predicted),
        prediction_interval=Interval(lower=round(forecast.lower), upper=round(forecast.upper)),
        demand_level=level,
        model_name=forecast.champion.name,
        model_version=forecast.champion.version,
    )


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


@router.post("/predict")
def predict(body: PredictRequest, service: Service, request: Request) -> PredictResponse:
    """Forecast one hour. Past demand is looked up; send the weather forecast for that hour."""
    started = time.perf_counter()
    (forecast,) = service.forecast([body.to_query()])
    prediction = render(forecast, request.app.state.demand_levels)
    return PredictResponse(**prediction.model_dump(), latency_ms=elapsed_ms(started))


@router.post("/predict/batch")
def predict_batch(body: BatchRequest, service: Service, request: Request) -> BatchResponse:
    """Forecast up to 100 hours. If one cannot be forecast, the whole batch is refused."""
    started = time.perf_counter()
    forecasts = service.forecast([r.to_query() for r in body.requests])
    predictions = [render(f, request.app.state.demand_levels) for f in forecasts]
    return BatchResponse(predictions=predictions, latency_ms=elapsed_ms(started))


@router.get("/forecast")
def forecast(
    service: Service,
    request: Request,
    made_at: Annotated[
        SeoulHour | None, Query(description="Default: a day before the end.")
    ] = None,
) -> ForecastResponse:
    """The next 24 hours, as if it were ``made_at``. A replay of historical data, not live."""
    now, forecasts = service.next_day(to_dataset_time(made_at) if made_at else None)
    return ForecastResponse(
        made_at=now.tz_localize(SEOUL).to_pydatetime(),
        predictions=[render(f, request.app.state.demand_levels) for f in forecasts],
    )
