from datetime import datetime
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, create_model

from bikeops.inference.service import Query
from bikeops.validation.schema import WEATHER_RANGES

SEOUL = ZoneInfo("Asia/Seoul")
MAX_BATCH = 100
EXAMPLE_WEATHER = {
    "temperature_c": 6.5,
    "humidity_pct": 45,
    "wind_speed_ms": 1.4,
    "visibility_10m": 1800,
    "dew_point_c": -4.6,
    "solar_radiation_mj_m2": 0.0,
    "rainfall_mm": 0,
    "snowfall_cm": 0,
}


def whole_hour_in_seoul(value: datetime) -> datetime:
    """Times without a zone are read as Seoul time."""
    value = value.replace(tzinfo=SEOUL) if value.tzinfo is None else value.astimezone(SEOUL)
    if value.minute or value.second or value.microsecond:
        raise ValueError("must be a whole hour")
    return value


SeoulHour = Annotated[datetime, AfterValidator(whole_hour_in_seoul)]


def to_dataset_time(value: datetime) -> pd.Timestamp:
    return pd.Timestamp(value).tz_localize(None)


# the same limits that validate the training data
Weather = create_model(
    "Weather",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE_WEATHER}),
    **{
        name: (Annotated[float, Field(ge=low, le=high, allow_inf_nan=False)], ...)
        for name, (low, high) in WEATHER_RANGES.items()
    },
)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast_time: SeoulHour = Field(
        description="The hour to forecast. Read as Seoul time if it has no time zone.",
        examples=["2018-11-30T18:00:00+09:00"],
    )
    horizon_hours: Literal[1, 24] = Field(24, description="How far ahead the forecast is made.")
    weather: Weather = Field(description="Weather forecast for that hour.")
    is_holiday: bool = False

    def to_query(self) -> Query:
        return Query(
            time=to_dataset_time(self.forecast_time),
            horizon=self.horizon_hours,
            weather=self.weather.model_dump(),
            is_holiday=self.is_holiday,
        )


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requests: list[PredictRequest] = Field(min_length=1, max_length=MAX_BATCH)


class Interval(BaseModel):
    lower: int
    upper: int


class Prediction(BaseModel):
    prediction_id: str
    forecast_time: datetime
    horizon_hours: int
    predicted_rentals: int
    prediction_interval: Interval = Field(description="Range meant to hold 90% of outcomes.")
    demand_level: Literal["low", "medium", "high"]
    model_name: str
    model_version: str


class PredictResponse(Prediction):
    latency_ms: float


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    latency_ms: float


class ForecastResponse(BaseModel):
    made_at: datetime
    weather_source: Literal["recorded"] = Field(
        "recorded", description="Historical replay: recorded weather stands in for a forecast."
    )
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    name: str
    version: str
    horizon_hours: int
    run_id: str
    git_commit: str
    trained_until: str
    promoted_at: str | None
    test_mae: float
    test_interval_coverage: float


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


class Health(BaseModel):
    status: Literal["ok", "ready"]


class Readiness(Health):
    prediction_log: Literal["ok", "unavailable", "off"]


class SavedPrediction(BaseModel):
    prediction_id: str
    created_at: datetime
    forecast_time: datetime
    horizon_hours: int
    predicted_rentals: int
    prediction_interval: Interval
    model_name: str
    model_version: str
    actual_rentals: int | None = Field(description="Empty until the actual demand is known.")


class HistoryResponse(BaseModel):
    predictions: list[SavedPrediction]


class ModelPerformance(BaseModel):
    model_name: str
    model_version: str
    hours: int
    mae: float
    bias: float = Field(description="Above zero: forecasts are too high on average.")
    interval_coverage: float


class PerformanceResponse(BaseModel):
    models: list[ModelPerformance]


class ColumnDrift(BaseModel):
    distance: float = Field(
        description="From the training period, in standard deviations (Wasserstein distance)."
    )
    limit: float = Field(description="99% of the weeks in the training period were closer.")
    drifted: bool


class DriftCheck(BaseModel):
    model_name: str
    model_version: str
    status: Literal["ok", "drift", "degraded", "not_enough_data"] = Field(
        description="drift: have a look. degraded: hardly better than repeating yesterday."
    )
    window_start: datetime
    window_end: datetime
    checked_at: datetime
    hours: int
    mae: float | None
    naive_mae: float | None = Field(description="Error of repeating the same hour of yesterday.")
    columns: dict[str, ColumnDrift]


class DriftResponse(BaseModel):
    models: list[DriftCheck]
