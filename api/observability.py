"""One JSON object per log line, and an ID that follows each request."""

import json
import logging
import re
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime

from fastapi import FastAPI, Request

from api.errors import error_response

request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
log = logging.getLogger("bikeops.api")
SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "message": record.getMessage(),
            "request_id": request_id.get(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def setup_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    log.handlers = [handler]
    log.setLevel(level)
    log.propagate = False


def add_request_logging(app: FastAPI) -> None:
    @app.middleware("http")
    async def log_request(request: Request, call_next):
        given = request.headers.get("X-Request-ID", "")
        # an arbitrary header must not be able to write into the logs
        rid = given if SAFE_ID.fullmatch(given) else uuid.uuid4().hex
        token = request_id.set(rid)
        request.state.request_id = rid
        started = time.perf_counter()
        try:
            try:
                response = await call_next(request)
            except Exception:
                log.exception("unhandled error")
                response = error_response(request, 500, "internal_error", "something went wrong")
            response.headers["X-Request-ID"] = rid
            seconds = time.perf_counter() - started
            route = request.scope.get("route")
            app.state.metrics.answered(
                # anyone can send any method or path; only known ones become labels
                request.method if route else "other",
                route.path if route else "unknown",
                response.status_code,
                seconds,
            )
            log.info(
                "request",
                extra={
                    "fields": {
                        "method": request.method,
                        "path": request.url.path,
                        "status": response.status_code,
                        "ms": round(seconds * 1000, 1),
                    }
                },
            )
            return response
        finally:
            request_id.reset(token)
