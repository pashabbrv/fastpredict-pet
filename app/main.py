from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from sklearn.pipeline import Pipeline

from app.model_loader import load_model, predict
from app.schemas import InputData, PredictionResponse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = load_model()

    try:
        yield
    finally:
        del app.state.model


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

    result = predict(model, data.to_features())

    return PredictionResponse(**result)
