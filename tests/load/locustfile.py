"""Pretend to be many people using the API at the same time. See docs/performance.md."""

import random
from datetime import datetime, timedelta

from locust import HttpUser, between, task

FIRST_DAY = datetime(2018, 1, 1)
WEATHER = {
    "temperature_c": 18,
    "humidity_pct": 60,
    "dew_point_c": 10,
    "rainfall_mm": 0,
    "wind_speed_ms": 1.5,
    "visibility_10m": 1800,
    "solar_radiation_mj_m2": 0,
    "snowfall_cm": 0,
}


class Visitor(HttpUser):
    wait_time = between(1, 3)  # seconds a person thinks before the next click

    @task(3)  # three times as often as the other task
    def one_hour(self):
        hour = FIRST_DAY + timedelta(hours=random.randrange(24 * 330))
        self.client.post(
            "/api/v1/predict",
            params={"what_if": True},  # do not spoil the saved forecasts
            json={"forecast_time": hour.isoformat(), "horizon_hours": 24, "weather": WEATHER},
            name="one hour",
        )

    @task(1)
    def whole_day(self):
        day = FIRST_DAY + timedelta(days=random.randrange(330))
        self.client.get("/api/v1/forecast", params={"made_at": day.isoformat()}, name="whole day")
