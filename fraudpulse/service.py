import json
import logging
import os
import re
import time
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .online import Conflict, Predictor, Store
from .registry import resolve


class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transaction_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,96}$")
    tx_datetime: datetime
    customer_id: int = Field(strict=True, ge=0, lt=2**63)
    terminal_id: int = Field(strict=True, ge=0, lt=2**63)
    amount: float = Field(strict=True, ge=0, le=1e9, allow_inf_nan=False)

    @field_validator("tx_datetime", mode="before")
    @classmethod
    def validate_stamp(cls, v):
        if not isinstance(v, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})", v
        ):
            raise ValueError("use ISO 8601")
        dt = datetime.fromisoformat(v)
        if dt.tzinfo is None or dt.microsecond or not 2018 <= dt.year <= 2100:
            raise ValueError("use seconds with explicit timezone")
        return dt


def create_app(url=None):
    counts = Counter()
    times = deque(maxlen=2000)

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = Predictor(resolve(os.getenv("MODEL_DIR", "artifacts")))
        app.state.store = Store(url or os.getenv("DATABASE_URL", "data/replay.db"))
        try:
            yield
        finally:
            app.state.store.close()

    app = FastAPI(title="FraudPulse", version="1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_payment(request: Request, exc: RequestValidationError):
        # Exclude raw request values, including NaN which cannot be encoded as JSON.
        issues = [
            {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        return JSONResponse({"detail": issues}, status_code=422)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            if request.method == "POST" and (
                not request.headers.get("content-length", "").isdigit()
                or int(request.headers["content-length"]) > 4096
                or "transfer-encoding" in request.headers
            ):
                response = JSONResponse(
                    {"detail": "provide Content-Length <= 4096"}, status_code=413
                )
            else:
                response = await call_next(request)
            status = response.status_code
            return response
        finally:
            if request.url.path in ("/score", "/v1/score"):
                counts[status] += 1
                times.append(1000 * (time.perf_counter() - start))
                if status >= 400:
                    logging.warning(
                        json.dumps({"event": "score_error", "status": status})
                    )

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse("web/index.html")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        try:
            with app.state.store.lock:
                app.state.store.query("SELECT 1 FROM events LIMIT 1")
            return {"ready": bool(app.state.predictor.model.is_fitted())}
        except Exception:
            raise HTTPException(503, "storage unavailable") from None

    @app.get("/model-info")
    def info():
        return app.state.predictor.meta

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        rows = [
            f'fp_requests_total{{status="{k}"}} {v}' for k, v in sorted(counts.items())
        ]
        rows.append(f"fp_recent_p95_ms {np.percentile(times, 95) if times else 0:.3f}")
        rows.append(
            'fp_model_info{version="'
            + app.state.predictor.meta["model_version"]
            + '"} 1'
        )
        return "\n".join(rows) + "\n"

    @app.post("/score", include_in_schema=False)
    @app.post("/v1/score")
    def score(p: Payment):
        try:
            return app.state.store.process(
                app.state.predictor,
                p.transaction_id,
                int(p.tx_datetime.timestamp()),
                p.customer_id,
                p.terminal_id,
                p.amount,
            )
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from None

    return app


app = create_app()
