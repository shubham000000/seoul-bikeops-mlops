import logging
import time
import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Query, Request

from api.dependencies import Service, Store
from api.metrics import Metrics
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
from bikeops.database.store import PredictionStore
from bikeops.inference.service import Forecast

router = APIRouter(prefix="/api/v1", tags=["predictions"])
log = logging.getLogger("bikeops.api")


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


def save(
    store: PredictionStore | None,
    forecasts: list[Forecast],
    predictions: list[Prediction],
    request_id: str,
    metrics: Metrics,
) -> None:
    """Runs after the answer was sent: a slow or absent database must not cost a forecast."""
    if store is None:
        return
    rows = [
        {
            "prediction_id": p.prediction_id,
            "request_id": request_id,
            "forecast_time": p.forecast_time,
            "horizon_hours": p.horizon_hours,
            "predicted": f.predicted,
            "lower": f.lower,
            "upper": f.upper,
            "model_name": p.model_name,
            "model_version": p.model_version,
            "is_holiday": f.query.is_holiday,
            "weather": f.query.weather,
        }
        for f, p in zip(forecasts, predictions, strict=True)
    ]
    try:
        store.save_predictions(rows)
    except Exception as exc:
        metrics.unsaved.inc(len(rows))
        # the rows go to the log, so they can still be recovered
        log.error(
            "predictions not saved",
            extra={"fields": {"cause": type(exc).__name__, "request_id": request_id, "rows": rows}},
        )


def count(forecasts: list[Forecast], metrics: Metrics) -> None:
    for f in forecasts:
        metrics.forecasts.labels(f.champion.name, f.champion.version).inc()


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


@router.post("/predict")
def predict(
    body: PredictRequest,
    service: Service,
    store: Store,
    request: Request,
    tasks: BackgroundTasks,
    what_if: Annotated[bool, Query(description="Only trying: the forecast is not saved.")] = False,
) -> PredictResponse:
    """Forecast one hour. Past demand is looked up; send the weather forecast for that hour."""
    started = time.perf_counter()
    (forecast,) = service.forecast([body.to_query()])
    prediction = render(forecast, request.app.state.demand_levels)
    metrics = request.app.state.metrics
    count([forecast], metrics)
    if not what_if:
        tasks.add_task(save, store, [forecast], [prediction], request.state.request_id, metrics)
    return PredictResponse(**prediction.model_dump(), latency_ms=elapsed_ms(started))


@router.post("/predict/batch")
def predict_batch(
    body: BatchRequest,
    service: Service,
    store: Store,
    request: Request,
    tasks: BackgroundTasks,
) -> BatchResponse:
    """Forecast up to 100 hours. If one cannot be forecast, the whole batch is refused."""
    started = time.perf_counter()
    forecasts = service.forecast([r.to_query() for r in body.requests])
    predictions = [render(f, request.app.state.demand_levels) for f in forecasts]
    metrics = request.app.state.metrics
    count(forecasts, metrics)
    tasks.add_task(save, store, forecasts, predictions, request.state.request_id, metrics)
    return BatchResponse(predictions=predictions, latency_ms=elapsed_ms(started))


@router.get("/forecast")
def forecast(
    service: Service,
    request: Request,
    made_at: Annotated[
        SeoulHour | None, Query(description="Default: a day before the end.")
    ] = None,
) -> ForecastResponse:
    """The next 24 hours, as if it were ``made_at``. A replay of historical data; not saved."""
    now, forecasts = service.next_day(to_dataset_time(made_at) if made_at else None)
    return ForecastResponse(
        made_at=now.tz_localize(SEOUL).to_pydatetime(),
        predictions=[render(f, request.app.state.demand_levels) for f in forecasts],
    )
