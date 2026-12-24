import logging

from fastapi import APIRouter, Depends, Request

from api.dependencies import Service, require_admin
from api.schemas import ModelInfo, ModelsResponse
from bikeops.inference.service import ForecastService, NotReady

router = APIRouter(prefix="/api/v1/model", tags=["model"])
log = logging.getLogger("bikeops.api")


def describe(service: ForecastService) -> ModelsResponse:
    if not service.champions:
        raise NotReady("models are not loaded")
    return ModelsResponse(
        models=[
            ModelInfo(
                name=c.name,
                version=c.version,
                horizon_hours=horizon,
                run_id=c.run_id,
                git_commit=c.git_commit,
                trained_until=c.trained_until,
                promoted_at=c.promoted_at,
                test_mae=round(c.test_scores["mae"], 1),
                test_interval_coverage=round(c.test_scores["interval_coverage"], 3),
            )
            for horizon, c in sorted(service.champions.items())
        ]
    )


@router.get("")
def active_models(service: Service) -> ModelsResponse:
    """Which versions are serving, and how they scored on the held-out test period."""
    return describe(service)


@router.post("/reload", dependencies=[Depends(require_admin)])
def reload_models(service: Service, request: Request) -> ModelsResponse:
    """Switch to the current champions after a promotion or rollback, without a restart."""
    try:
        request.app.state.load_models(service)
    except Exception as exc:
        log.exception("reload failed")
        raise NotReady("reload failed; the models loaded before are still serving") from exc
    return describe(service)
