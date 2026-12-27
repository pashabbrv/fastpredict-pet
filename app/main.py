from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import getenv
from time import perf_counter_ns

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sklearn.pipeline import Pipeline
from starlette.middleware.base import RequestResponseEndpoint

from app.metrics import RequestMetrics
from app.model_loader import load_model, predict
from app.schemas import (
    ErrorResponse,
    HealthResponse,
    InputData,
    MetricsResponse,
    PredictionResponse,
    UnavailableResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    inference_mode = getenv("INFERENCE_MODE", "threadpool")

    if inference_mode not in {"direct", "threadpool"}:
        raise ValueError("INFERENCE_MODE must be 'direct' or 'threadpool'")

    app.state.model = load_model()
    app.state.inference_mode = inference_mode
    app.state.metrics = RequestMetrics()
    app.state.prediction_metrics = RequestMetrics()

    try:
        yield
    finally:
        del app.state.model
        del app.state.inference_mode
        del app.state.metrics
        del app.state.prediction_metrics


app = FastAPI(
    title="FastPredict",
    description="High-performance ML inference service",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Echoing raw inputs such as infinity can break JSON serialization.
    errors = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.exception_handler(Exception)
async def internal_error(request: Request, exc: Exception) -> JSONResponse:
    # Starlette re-raises server errors for Uvicorn to log with the traceback.
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.middleware("http")
async def collect_metrics(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    start = perf_counter_ns()
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        duration_ms = (perf_counter_ns() - start) / 1_000_000

        metrics: RequestMetrics = request.app.state.metrics
        metrics.record(status_code, duration_ms)
        if request.method == "POST" and request.scope["path"] == "/predict":
            request.app.state.prediction_metrics.record(status_code, duration_ms)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def predict_endpoint(
    data: InputData,
    request: Request,
) -> PredictionResponse:
    model: Pipeline | None = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    features = data.to_features()

    if request.app.state.inference_mode == "direct":
        result = predict(model, features)
    else:
        result = await run_in_threadpool(
            predict,
            model,
            features,
        )

    return PredictionResponse(**result)


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": UnavailableResponse}},
)
async def health(request: Request) -> HealthResponse | JSONResponse:
    if getattr(request.app.state, "model", None) is None:
        return JSONResponse(
            status_code=503,
            content=UnavailableResponse(status="unavailable", model_loaded=False).model_dump(),
        )
    return HealthResponse(status="ok", model_loaded=True)


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics(request: Request) -> MetricsResponse:
    metrics: RequestMetrics = request.app.state.metrics

    return MetricsResponse(
        **metrics.snapshot(),
        predictions=request.app.state.prediction_metrics.snapshot(),
        inference_mode=request.app.state.inference_mode,
    )
