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


st.set_page_config(page_title="Seoul BikeOps", page_icon="🚲")
st.title("🚲 Seoul bike demand")
st.info("Historical replay demo: data from 2017 and 2018, not live.")

day = st.date_input(
    "Choose a day",
    value=date(2018, 10, 15),
    min_value=date(2018, 1, 1),
    max_value=date(2018, 11, 30),
)
forecast = get_forecast(day)

busiest = forecast["bikes"].idxmax()
quietest = ...  # your turn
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
