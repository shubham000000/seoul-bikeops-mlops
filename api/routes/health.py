from fastapi import APIRouter

from api.dependencies import Service, Store
from api.schemas import Health, Readiness
from bikeops.inference.service import NotReady

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
def live() -> Health:
    """The process is running. Failing means: restart it."""
    return Health(status="ok")


@router.get("/ready")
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
