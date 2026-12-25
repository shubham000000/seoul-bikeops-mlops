from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST

from api.dependencies import Service, Store
from api.schemas import Health, Readiness
from bikeops.inference.service import NotReady

router = APIRouter(tags=["health"])


@router.get("/health/live")
def live() -> Health:
    """The process is running. Failing means: restart it."""
    return Health(status="ok")


@router.get("/health/ready")
def ready(service: Service, store: Store) -> Readiness:
    """Models and history are loaded. Failing means: send no traffic yet.

    The database is reported but does not count: forecasts work without it.
    """
    if problems := service.problems():
        raise NotReady("; ".join(problems))
    if store is None:
        return Readiness(status="ready", prediction_log="off")
    try:
        store.ping()
    except Exception:
        return Readiness(status="ready", prediction_log="unavailable")
    return Readiness(status="ready", prediction_log="ok")


@router.get("/metrics", response_class=Response)
def metrics(request: Request) -> Response:
    """Counters and measurements for Prometheus."""
    return Response(request.app.state.metrics.text(), media_type=CONTENT_TYPE_LATEST)
