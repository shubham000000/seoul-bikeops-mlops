import httpx
import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT

ANSWERS = {
    "/health/ready": {"status": "ready"},
    "/api/v1/forecast": {
        # 100 bikes at midnight, one more every hour
        "predictions": [{"predicted_rentals": 100 + hour} for hour in range(24)]
    },
    "/api/v1/predict": {"predicted_rentals": 500},
    "/api/v1/drift": {
        "models": [
            {"model_name": "good", "status": "ok", "mae": 50, "naive_mae": 200},
            {"model_name": "weak", "status": "degraded", "mae": 190, "naive_mae": 200},
        ]
    },
}


def fake_api(url, **options):
    path = httpx.URL(url).path
    return httpx.Response(200, json=ANSWERS[path], request=httpx.Request("GET", url))


@pytest.fixture
def page(monkeypatch):
    monkeypatch.setattr(httpx, "get", fake_api)
    monkeypatch.setattr(httpx, "post", fake_api)
    return AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60)


def test_the_page_shows_the_forecast_and_the_model_health(page):
    page.run()
    assert not page.exception
    shown = {(m.label, m.value) for m in page.metric}
    assert ("Busiest hour", "23:00") in shown
    assert ("Quietest hour", "0:00") in shown  # your turn
    assert ("Better by", "75%") in shown
    assert [s.value for s in page.success] == ["Healthy"]
    assert [w.value for w in page.warning] == ["Hardly better than repeating yesterday"]


def test_a_missing_api_gives_a_clear_message(page, monkeypatch):
    def no_answer(url, **options):
        raise httpx.ConnectError("nobody is listening")

    monkeypatch.setattr(httpx, "get", no_answer)
    page.run()
    assert not page.exception
    assert "not running" in page.error[0].value
