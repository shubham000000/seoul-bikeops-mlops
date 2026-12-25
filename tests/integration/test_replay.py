import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings
from bikeops.config import load_params
from bikeops.database.actuals import actual_rows
from bikeops.features.build import WEATHER
from bikeops.inference.history import History
from bikeops.inference.service import ForecastService
from bikeops.ingestion import load_raw
from bikeops.validation.schema import WEATHER_RANGES
from pipelines import replay as module
from pipelines.replay import HOUR, Replay, forecast_weather
from tests.conftest import hourly_rows, write_csv
from tests.integration.test_api import champion

CONFIG = load_params()["replay"]
START = pd.Timestamp("2017-12-15 06:00")


@pytest.fixture
def df(tmp_path) -> pd.DataFrame:
    """Demand rises by one per hour; the stand-in model repeats the last known hour."""
    return load_raw(write_csv(tmp_path / "raw.csv", rows=hourly_rows(24 * 20)))


@pytest.fixture
def api(df, database_url):
    service = ForecastService(History(df), {1: champion(1), 24: champion(24)})
    with TestClient(create_app(service, Settings(database_url=database_url))) as client:
        yield client


def replay_of(df, store, api, **options) -> Replay:
    return Replay(df, store, api, CONFIG, [1, 24], sleep=lambda s: None, **options)


def test_accuracy_builds_up_as_demand_becomes_known(df, store, api):
    replay = replay_of(df, store, api)
    hours = replay.run(START, 26)
    next(hours)
    assert store.performance() == []  # both forecasts are about hours still to come
    next(hours)
    assert [(p.model_name, p.hours) for p in store.performance()] == [("bike-demand-1h", 1)]
    for _ in hours:
        pass
    scores = {p.model_name: (p.hours, p.mae) for p in store.performance()}
    assert scores == {"bike-demand-1h": (25, 1.0), "bike-demand-24h": (2, 24.0)}
    assert (replay.result.hours, replay.result.forecasts) == (26, 52)
    assert store.last_actual() == (START + 25 * HOUR).tz_localize("Asia/Seoul")


def test_the_end_of_the_data_ends_the_replay(df, store, api):
    last = df["timestamp"].iloc[-1]
    replay = replay_of(df, store, api)
    assert list(replay.run(last - HOUR, 100)) == [last - HOUR, last]
    assert replay.result.forecasts == 1


def test_a_client_tries_again_and_then_goes_on(df, store):
    answers = iter([500, 503, 200] + [500] * 4 + [200])
    waits = []
    api = httpx.Client(
        base_url="http://api",
        transport=httpx.MockTransport(lambda request: httpx.Response(next(answers))),
    )
    replay = Replay(df, store, api, CONFIG, [1], sleep=waits.append)
    assert len(list(replay.run(START, 3))) == 3
    assert replay.result.failed_requests == 1
    assert replay.result.forecasts == 2
    assert waits == [0.5, 2.0] + [0.5, 2.0, 5.0]


def test_a_mistake_in_the_request_stops_the_replay(df, store):
    api = httpx.Client(
        base_url="http://api", transport=httpx.MockTransport(lambda r: httpx.Response(422))
    )
    with pytest.raises(httpx.HTTPStatusError):
        list(Replay(df, store, api, CONFIG, [1]).run(START, 1))


def test_weather_errors_are_repeatable_plausible_and_grow_with_the_horizon(df):
    errors = CONFIG["weather_error"]

    def spread(horizon: int, name: str) -> float:
        made = [forecast_weather(r, horizon, errors, 1.0, 7)[name] - r[name] for r in rows]
        return float(np.std(made))

    rows = [row for _, row in df.iloc[:400].iterrows()]
    assert forecast_weather(rows[0], 24, errors, 0, 7) == {n: float(rows[0][n]) for n in WEATHER}
    assert forecast_weather(rows[0], 24, errors, 1, 7) == forecast_weather(
        rows[0], 24, errors, 1, 7
    )
    assert spread(24, "temperature_c") == pytest.approx(errors["temperature_c"], rel=0.15)
    assert spread(1, "temperature_c") < 0.5 * spread(24, "temperature_c")
    for row in rows[:100]:
        weather = forecast_weather(row, 24, errors, 5.0, 7)
        assert weather["rainfall_mm"] == 0  # it was dry
        assert all(low <= weather[n] <= high for n, (low, high) in WEATHER_RANGES.items())


def test_command_continues_and_starts_afresh(df, store, api, database_url, monkeypatch, capsys):
    params = load_params()
    params["replay"]["start"] = str(START)
    monkeypatch.setattr(module, "load_params", lambda: params)
    monkeypatch.setattr(module, "load_processed", lambda p: df)
    monkeypatch.setattr(module.httpx, "Client", lambda **options: api)
    monkeypatch.setenv("BIKEOPS_DATABASE_URL", database_url)
    store.save_actuals(actual_rows(df[df["timestamp"] < START]))

    assert module.main(["--days", "1"]) == 0
    assert "24 hours, 48 forecasts, 0 failed" in capsys.readouterr().out
    assert module.main(["--days", "1"]) == 0  # goes on with the next day
    assert store.last_actual() == (START + 47 * HOUR).tz_localize("Asia/Seoul")

    assert module.main(["--days", "1", "--fresh"]) == 0
    assert store.last_actual() == (START + 23 * HOUR).tz_localize("Asia/Seoul")
    assert len(store.recent(500)) == 48
    module.main(["--days", "99"])
    capsys.readouterr()
    assert module.main([]) == 0
    assert "end of the data" in capsys.readouterr().out


def test_command_needs_a_database(monkeypatch, capsys):
    monkeypatch.delenv("BIKEOPS_DATABASE_URL", raising=False)
    assert module.main([]) == 1
