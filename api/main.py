"""uvicorn api.main:app --port 8000"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.errors import add_error_handlers
from api.metrics import Metrics
from api.observability import add_request_logging, setup_logging
from api.routes import health, history, models, predictions
from api.settings import Settings
from bikeops import __version__
from bikeops.config import load_params
from bikeops.database.store import PredictionStore
from bikeops.inference.champions import load_exported, load_from_registry
from bikeops.inference.history import History
from bikeops.inference.service import ForecastService
from bikeops.training.train import load_processed

log = logging.getLogger("bikeops.api")


def create_app(service: ForecastService | None = None, settings: Settings | None = None) -> FastAPI:
    """Tests pass a ready service; otherwise history and champions are loaded at startup."""
    settings = settings or Settings()
    params = load_params()
    setup_logging(settings.log_level)

    def load_models(target: ForecastService) -> None:
        folder = settings.champions_dir
        target.load_models(lambda: load_exported(folder) if folder else load_from_registry(params))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is None:
            # a missing file or model must not stop the process: /health/ready says what is
            # wrong, and once a champion exists /api/v1/model/reload picks it up
            try:
                app.state.service.history = History(load_processed(params))
            except Exception:
                log.exception("history could not be loaded")
            try:
                load_models(app.state.service)
            except Exception:
                log.exception("models could not be loaded")
        yield
        if app.state.store:
            app.state.store.close()
        log.info("shutting down")

    app = FastAPI(
        title="Seoul BikeOps",
        version=__version__,
        description="Hourly demand forecasts for Seoul's public bikes. Historical replay of "
        "December 2017 to November 2018, not live data. Forecasts assume the service is open.",
        lifespan=lifespan,
    )
    app.state.service = service or ForecastService()
    app.state.settings = settings
    url = settings.database_url
    app.state.store = PredictionStore.connect(url.get_secret_value()) if url else None
    app.state.metrics = Metrics(app.state.service, app.state.store)
    app.state.demand_levels = params["serving"]["demand_levels"]
    app.state.load_models = load_models
    add_request_logging(app)
    add_error_handlers(app)
    for router in (health.router, predictions.router, history.router, models.router):
        app.include_router(router)
    return app


app = create_app()
