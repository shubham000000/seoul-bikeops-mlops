import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.settings import Settings
from bikeops.database.store import PredictionStore
from bikeops.inference.service import ForecastService


def get_service(request: Request) -> ForecastService:
    return request.app.state.service


def get_store(request: Request) -> PredictionStore | None:
    return request.app.state.store


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


Service = Annotated[ForecastService, Depends(get_service)]
Store = Annotated[PredictionStore | None, Depends(get_store)]
bearer = HTTPBearer(auto_error=False)


def require_admin(
    settings: Annotated[Settings, Depends(get_settings)],
    given: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> None:
    if settings.admin_token is None:
        raise HTTPException(403, "administrative operations are switched off")
    expected = settings.admin_token.get_secret_value().encode()
    if given is None or not secrets.compare_digest(given.credentials.encode(), expected):
        raise HTTPException(401, "a valid bearer token is required")
