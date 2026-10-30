"""FastAPI service: GET /health, POST /predict, GET /drift. Run with `uvicorn api.main:app`."""

import logging
import math
import os
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from sklearn.compose import ColumnTransformer
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.prediction_log import PredictionLog
from api.schemas import DriftResponse, HealthResponse, PredictRequest, PredictResponse
from src import config, drift, registry

logger = logging.getLogger(__name__)

ARTIFACT_DIR_ENV = "CHURN_ARTIFACT_DIR"
DB_PATH_ENV = "CHURN_DB_PATH"
DEFAULT_DB_PATH = config.LOG_DIR / "predictions.db"


class UnknownModelError(ValueError):
    """The requested serving model is not a candidate (a configuration error)."""


@dataclass
class ServingModel:
    preprocessor: ColumnTransformer
    model: registry.Model
    name: str
    version: str
    threshold: float


def load_serving_model(artifact_dir: Path, model_name: str | None = None) -> ServingModel:
    """Load the preprocessor and one model; name defaults to CHURN_MODEL, then model_meta.json.

    Raises registry.ArtifactMismatchError if the files are not the ones meta was written for.
    """
    meta = registry.load_meta(artifact_dir)
    name = model_name or os.environ.get(config.MODEL_ENV_VAR) or meta["model_name"]
    if name not in config.SERVING_CANDIDATES:
        raise UnknownModelError(
            f"{config.MODEL_ENV_VAR}={name!r} is not one of {config.SERVING_CANDIDATES}"
        )
    registry.verify_model(artifact_dir, name, meta)
    return ServingModel(
        preprocessor=registry.load_preprocessor(artifact_dir),
        model=registry.load_model(artifact_dir, name, meta),
        name=name,
        version=meta["versions"][name],
        threshold=meta["thresholds"][name],
    )


def request_to_frame(req: PredictRequest) -> pd.DataFrame:
    """One-row DataFrame with the training feature columns; a null TotalCharges becomes NaN."""
    row = req.model_dump()
    if row["TotalCharges"] is None:
        row["TotalCharges"] = np.nan
    return pd.DataFrame([row], columns=config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES)


def load_drift_reference(artifact_dir: Path) -> dict:
    """Reference stats checked against model_meta.json and the fields /drift needs."""
    expected = registry.load_meta(artifact_dir).get("reference_version")
    if expected is None:
        raise ValueError("model_meta.json has no reference_version (older artifacts); retrain")
    reference = registry.load_reference(artifact_dir, expected)
    drift.validate_reference(reference)
    return reference


class BodySizeLimit:
    """ASGI middleware: 413 for request bodies over `max_bytes`, chunked or not."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        length = dict(scope["headers"]).get(b"content-length")
        if length is not None and (not length.isdigit() or int(length) > self.max_bytes):
            response = JSONResponse(status_code=413, content={"detail": TOO_LARGE})
            await response(scope, receive, send)
            return
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:  # FastAPI re-raises this as a 413 response
                    raise HTTPException(status_code=413, detail=TOO_LARGE)
            return message

        await self.app(scope, limited_receive, send)


TOO_LARGE = "Request body too large"


def create_app(
    artifact_dir: Path | str | None = None,
    db_path: Path | str | None = None,
    model_name: str | None = None,
) -> FastAPI:
    """Build the app; paths default to CHURN_ARTIFACT_DIR / CHURN_DB_PATH."""
    artifact_dir = Path(artifact_dir or os.environ.get(ARTIFACT_DIR_ENV, config.ARTIFACT_DIR))
    prediction_log = PredictionLog(db_path or os.environ.get(DB_PATH_ENV, DEFAULT_DB_PATH))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            app.state.serving = load_serving_model(artifact_dir, model_name)
        except UnknownModelError:
            raise
        except registry.ArtifactMismatchError as exc:
            logger.warning("Model artifacts could not be loaded (%s); serving 503.", exc)
            app.state.serving = None
        except FileNotFoundError as exc:
            logger.warning("Model artifacts could not be loaded (%s); serving 503.", exc)
            app.state.serving = None
        except Exception:
            logger.exception("Model artifacts could not be loaded (corrupt?); serving 503.")
            app.state.serving = None
        app.state.reference = None
        if app.state.serving is not None:
            try:
                app.state.reference = load_drift_reference(artifact_dir)
            except (OSError, ValueError) as exc:
                logger.warning("Drift reference stats not loaded (%s); /drift serving 503.", exc)
        yield

    app = FastAPI(title="Churn prediction API", lifespan=lifespan)
    app.add_middleware(BodySizeLimit, max_bytes=config.MAX_REQUEST_BYTES)
    app.state.prediction_log = prediction_log

    def log_health() -> dict:
        return {
            "prediction_log": prediction_log.status(),
            "log_write_failures": prediction_log.write_failures,
        }

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Omit the rejected input: it may be NaN (not JSON-serializable), huge, or an identifier.
        detail = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> Response:
        # FastAPI answers 400 when its JSON parser fails outright, as extreme nesting does
        # (RecursionError). Every other bad body is a 422, so this one is too.
        if exc.status_code == 400:
            detail = [{"type": "json_invalid", "loc": ["body"], "msg": "Body is not valid JSON"}]
            return JSONResponse(status_code=422, content={"detail": detail})
        return await http_exception_handler(request, exc)

    @app.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse, "description": "Model not loaded"}},
    )
    def health(request: Request) -> HealthResponse | JSONResponse:
        serving: ServingModel | None = request.app.state.serving
        if serving is None:
            body = HealthResponse(
                status="unavailable",
                model_loaded=False,
                model_name=None,
                model_version=None,
                **log_health(),
            )
            return JSONResponse(status_code=503, content=body.model_dump())
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=serving.name,
            model_version=serving.version,
            **log_health(),
        )

    @app.post(
        "/predict",
        response_model=PredictResponse,
        responses={
            413: {"description": "Request body too large"},
            500: {"description": "The model returned an invalid score"},
            503: {"description": "Model not loaded"},
        },
    )
    def predict(req: PredictRequest, request: Request) -> PredictResponse:
        serving: ServingModel | None = request.app.state.serving
        if serving is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        start = time.perf_counter()
        frame = request_to_frame(req)
        probability = float(serving.model.predict_proba(serving.preprocessor.transform(frame))[0])
        latency_ms = (time.perf_counter() - start) * 1000.0
        if not (math.isfinite(probability) and 0.0 <= probability <= 1.0):
            # The input bounds should make this impossible; never return or log a bad score.
            logger.error("Model %s returned an invalid score: %r", serving.name, probability)
            raise HTTPException(status_code=500, detail="The model returned an invalid score")
        prediction = probability >= serving.threshold

        try:
            request.app.state.prediction_log.write(
                serving.version, req.model_dump(), probability, prediction, latency_ms
            )
        except (sqlite3.Error, OSError) as exc:
            logger.warning("Prediction log write failed: %s", exc)

        return PredictResponse(
            churn_probability=probability,
            churn_prediction=prediction,
            threshold=serving.threshold,
            model_name=serving.name,
            model_version=serving.version,
            latency_ms=latency_ms,
        )

    @app.get(
        "/drift",
        response_model=DriftResponse,
        responses={503: {"description": "Model, reference stats or prediction log unavailable"}},
    )
    def drift_status(
        request: Request,
        window: int = Query(config.DRIFT_WINDOW, ge=1, le=10_000),
    ) -> DriftResponse:
        """Compare the latest `window` predictions by the served model with the training data."""
        serving: ServingModel | None = request.app.state.serving
        if serving is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        if request.app.state.reference is None:
            raise HTTPException(
                status_code=503,
                detail="Drift reference stats not available; retrain to create them",
            )
        try:
            rows, n_skipped = request.app.state.prediction_log.recent(window, serving.version)
        except (sqlite3.Error, OSError) as exc:
            logger.warning("Prediction log read failed: %s", exc)
            raise HTTPException(status_code=503, detail="Prediction log unavailable") from exc

        if n_skipped:
            logger.warning(
                "Skipped %d unreadable prediction log rows in the /drift window", n_skipped
            )
        columns = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
        current = pd.DataFrame([features for features, _ in rows], columns=columns)
        report = drift.drift_report(
            request.app.state.reference,
            current,
            probabilities=[probability for _, probability in rows],
            model_name=serving.name,
        )
        return DriftResponse(
            window=window,
            n_skipped=n_skipped,
            model_name=serving.name,
            model_version=serving.version,
            **report,
        )

    return app


app = create_app()
