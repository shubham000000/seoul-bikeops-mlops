"""What Prometheus reads from /metrics.

Labels only take values from a small fixed set (route templates, model names), never raw paths or
IDs: every new combination would be stored as another time series.
"""

import logging
from collections.abc import Iterator

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.platform_collector import PlatformCollector
from prometheus_client.process_collector import ProcessCollector

from bikeops.database.models import DriftCheckRow
from bikeops.database.store import PredictionStore
from bikeops.inference.service import ForecastService

log = logging.getLogger("bikeops.api")
SECONDS = (0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2.5, 5)
STATUSES = ("ok", "drift", "degraded", "not_enough_data")
MODEL = ["model_name", "model_version"]


class StateCollector:
    """Read when Prometheus asks, so the values cannot be out of date."""

    def __init__(self, service: ForecastService, store: PredictionStore | None):
        self.service, self.store = service, store
        self.checks: list[DriftCheckRow] = []

    def collect(self) -> Iterator[Metric]:
        ready = GaugeMetricFamily("bikeops_ready", "1 if models and history are loaded")
        ready.add_metric([], 0 if self.service.problems() else 1)
        yield ready
        info = GaugeMetricFamily("bikeops_model_info", "Model versions now serving", labels=MODEL)
        for c in self.service.champions.values():
            info.add_metric([c.name, c.version], 1)
        yield info
        if self.store is not None:
            yield from self.database()

    def database(self) -> Iterator[Metric]:
        up = GaugeMetricFamily("bikeops_database_up", "1 if the database answers")
        try:
            self.checks = self.store.latest_checks()
            up.add_metric([], 1)
        except Exception as exc:
            # keep the last known checks: a degraded model does not recover when the database stops
            log.warning("model checks not read", extra={"fields": {"cause": type(exc).__name__}})
            up.add_metric([], 0)
        yield up

        def gauge(name: str, text: str, labels: list[str] = MODEL) -> GaugeMetricFamily:
            return GaugeMetricFamily(f"bikeops_check_{name}", text, labels=labels)

        mae = gauge("mae", "Mean absolute error over the checked week")
        naive = gauge("naive_mae", "The same for repeating yesterday")
        drifted = gauge("drifted_columns", "Columns that drifted")
        time = gauge("timestamp_seconds", "When the check ran")
        status = gauge("status", "1 for the status of the newest check", [*MODEL, "status"])
        for c in self.checks:
            key = [c.model_name, c.model_version]
            if c.mae is not None and c.naive_mae is not None:
                mae.add_metric(key, c.mae)
                naive.add_metric(key, c.naive_mae)
            drifted.add_metric(key, sum(v["drifted"] for v in c.columns.values()))
            time.add_metric(key, c.checked_at.timestamp())
            for name in STATUSES:
                status.add_metric([*key, name], c.status == name)
        yield from (mae, naive, drifted, time, status)


class Metrics:
    """One registry per app, so that tests can create many apps."""

    def __init__(self, service: ForecastService, store: PredictionStore | None):
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "bikeops_http_requests_total",
            "Answered requests",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.seconds = Histogram(
            "bikeops_http_request_seconds",
            "Time until the answer was ready",
            ["method", "route"],
            buckets=SECONDS,
            registry=self.registry,
        )
        self.forecasts = Counter(
            "bikeops_forecasts_total", "Forecasts made", MODEL, registry=self.registry
        )
        # exists from the start: an alert on its increase would miss the first one otherwise
        self.unsaved = Counter(
            "bikeops_forecasts_not_saved_total",
            "Forecasts that could not be written to the database",
            registry=self.registry,
        )
        self.registry.register(StateCollector(service, store))
        ProcessCollector(registry=self.registry)
        PlatformCollector(registry=self.registry)

    def answered(self, method: str, route: str, status: int, seconds: float) -> None:
        self.requests.labels(method, route, status).inc()
        self.seconds.labels(method, route).observe(seconds)

    def text(self) -> bytes:
        return generate_latest(self.registry)
