from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import getenv

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from sklearn.pipeline import Pipeline

from app.model_loader import load_model, predict
from app.schemas import InputData, PredictionResponse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    inference_mode = getenv("INFERENCE_MODE", "threadpool")

    if inference_mode not in {"direct", "threadpool"}:
        raise ValueError("INFERENCE_MODE must be 'direct' or 'threadpool'")

    app.state.model = load_model()
    app.state.inference_mode = inference_mode

    try:
        yield
    finally:
        del app.state.model
        del app.state.inference_mode


app = FastAPI(
    title="FastPredict",
    description="High-performance ML inference service",
    version="0.1.0",
    lifespan=lifespan,
)


@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(
    data: InputData,
    request: Request,
) -> PredictionResponse:
    model: Pipeline = request.app.state.model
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
