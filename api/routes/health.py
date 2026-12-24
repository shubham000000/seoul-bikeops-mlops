from fastapi import APIRouter

from api.dependencies import Service
from api.schemas import Health
from bikeops.inference.service import NotReady

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
def live() -> Health:
    """The process is running. Failing means: restart it."""
    return Health(status="ok")


@router.get("/ready")
def ready(service: Service) -> Health:
    """Models and history are loaded. Failing means: send no traffic yet."""
    if problems := service.problems():
        raise NotReady("; ".join(problems))
    return Health(status="ready")
