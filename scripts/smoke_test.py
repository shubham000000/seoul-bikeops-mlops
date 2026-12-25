"""Ask a running API for a forecast and check that it was saved and scored.

python scripts/smoke_test.py [http://127.0.0.1:8000]
"""

import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
# a rainy evening whose actual demand is known from the start, i.e. before the replay
REQUEST = {
    "forecast_time": "2018-10-05T18:00:00+09:00",
    "horizon_hours": 24,
    "weather": {
        "temperature_c": 16.7,
        "humidity_pct": 96.0,
        "wind_speed_ms": 1.6,
        "visibility_10m": 1461.0,
        "dew_point_c": 16.0,
        "solar_radiation_mj_m2": 0.03,
        "rainfall_mm": 1.0,
        "snowfall_cm": 0.0,
    },
}


def call(path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body else None
    request = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def main() -> None:
    ready = call("/health/ready")
    assert ready == {"status": "ready", "prediction_log": "ok"}, ready
    made = call("/api/v1/predict", REQUEST)
    interval = made["prediction_interval"]
    assert interval["lower"] <= made["predicted_rentals"] <= interval["upper"], made
    for _ in range(20):  # saving happens just after the answer
        saved = {p["prediction_id"]: p for p in call("/api/v1/predictions")["predictions"]}
        if made["prediction_id"] in saved:
            break
        time.sleep(0.25)
    actual = saved[made["prediction_id"]]["actual_rentals"]
    assert actual is not None, "the actual demand is not loaded"
    assert call("/api/v1/performance")["models"]
    print(f"OK: forecast {made['predicted_rentals']}, actual {actual}, saved and scored")


if __name__ == "__main__":
    main()
