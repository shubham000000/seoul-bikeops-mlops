"""The page people see. It only talks to the API, like any other client.

streamlit run dashboard/app.py
"""

import os
from datetime import date, timedelta

import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("BIKEOPS_API_URL", "http://127.0.0.1:8000")


def get_forecast(day: date) -> pd.DataFrame:
    """The 24 hours of one day, as they would have been forecast the evening before."""
    evening_before = f"{day - timedelta(days=1)}T23:00:00"
    answer = httpx.get(f"{API}/api/v1/forecast", params={"made_at": evening_before}, timeout=10)
    answer.raise_for_status()
    predictions = answer.json()["predictions"]
    return pd.DataFrame(
        {
            "hour": range(24),
            "bikes": [p["predicted_rentals"] for p in predictions],
        }
    ).set_index("hour")


def try_weather(day: date, hour: int, temperature: float, humidity: int, rain: float) -> int:
    """Forecast one hour with made-up weather. The API does not save it."""
    request = {
        "forecast_time": f"{day}T{hour:02d}:00:00",
        "horizon_hours": 24,
        "weather": {
            "temperature_c": temperature,
            "humidity_pct": humidity,
            "dew_point_c": temperature - (100 - humidity) / 5,  # a common rule of thumb
            "rainfall_mm": rain,
            # the rest stays the same
            "wind_speed_ms": 1.5,
            "visibility_10m": 1800,
            "solar_radiation_mj_m2": 1.0 if 9 <= hour <= 16 else 0.0,
            "snowfall_cm": 0,
        },
    }
    answer = httpx.post(f"{API}/api/v1/predict", params={"what_if": True}, json=request, timeout=10)
    answer.raise_for_status()
    return answer.json()["predicted_rentals"]


st.set_page_config(page_title="Seoul BikeOps", page_icon="🚲")
st.title("🚲 Seoul bike demand")
st.info("Historical replay demo: data from 2017 and 2018, not live.")

try:
    httpx.get(f"{API}/health/ready", timeout=5).raise_for_status()
except httpx.HTTPError:
    st.error("The forecast service is not running. Start it with `make up`, then reload.")
    st.stop()

day = st.date_input(
    "Choose a day",
    value=date(2018, 10, 15),
    min_value=date(2018, 1, 1),
    max_value=date(2018, 11, 30),
)
forecast = get_forecast(day)

busiest = forecast["bikes"].idxmax()
quietest = forecast["bikes"].idxmin()
left, right = st.columns(2)
left.metric(
    "Busiest hour",
    f"{busiest}:00",
    f"{forecast['bikes'].max()} bikes",
    delta_color="off",
    delta_arrow="off",
)
right.metric(
    "Quietest hour",
    f"{quietest}:00",
    f"{forecast['bikes'].min()} bikes",
    delta_color="off",
    delta_arrow="off",
)

st.subheader("Bikes rented per hour")
st.line_chart(forecast, y="bikes")


st.header("What if the weather changes?")
hour = st.slider("Hour", 0, 23, 18)
temperature = st.slider("Temperature (°C)", -15, 38, 18)
humidity = st.slider("Humidity (%)", 20, 100, 60)
rain = st.slider("Rain (mm per hour)", 0.0, 20.0, 5.0)

with_rain = try_weather(day, hour, temperature, humidity, rain)
without_rain = try_weather(day, hour, temperature, humidity, 0)
st.metric(
    f"Bikes at {hour}:00",
    with_rain,
    f"{with_rain - without_rain} because of rain",
)
st.caption("Made-up weather for trying things out. These forecasts are not saved.")


STATUS = {
    "ok": "Healthy",
    "drift": "The data looks unusual",
    "degraded": "Hardly better than repeating yesterday",
    "not_enough_data": "Not enough forecasts to judge yet",
}

st.header("How good are the forecasts?")
answer = httpx.get(f"{API}/api/v1/drift", timeout=10)
answer.raise_for_status()
checks = answer.json()["models"]
if not checks:
    st.write("No check yet. Run `make replay` and then `make monitor`.")

for check in checks:
    with st.container(border=True):
        st.subheader(check["model_name"])
        message = STATUS[check["status"]]
        if check["status"] == "ok":
            st.success(message)
        else:
            st.warning(message)
        if check["mae"] is not None and check["naive_mae"]:
            better = 1 - check["mae"] / check["naive_mae"]
            first, second, third = st.columns(3)
            first.metric("Average error", f"{check['mae']:.0f} bikes")
            second.metric("Repeating yesterday", f"{check['naive_mae']:.0f} bikes")
            third.metric("Better by", f"{better:.0%}")
