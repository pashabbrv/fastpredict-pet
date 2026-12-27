from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

# Technical input ceiling for the Iris pipeline, not a biological cutoff.
MAX_FEATURE = float(np.finfo(np.float32).max)

PositiveFeature = Annotated[
    float,
    Field(gt=0, le=MAX_FEATURE, strict=True, allow_inf_nan=False),
]


class InputData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sepal_length: PositiveFeature
    sepal_width: PositiveFeature
    petal_length: PositiveFeature
    petal_width: PositiveFeature

    def to_features(self) -> list[float]:
        return [
            self.sepal_length,
            self.sepal_width,
            self.petal_length,
            self.petal_width,
        ]


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: Literal[True]


class UnavailableResponse(BaseModel):
    status: Literal["unavailable"]
    model_loaded: Literal[False]


class ErrorResponse(BaseModel):
    detail: str


class RequestStats(BaseModel):
    total_requests: int
    failed_requests: int
    average_response_time_ms: float
    status_codes: dict[int, int]


class MetricsResponse(RequestStats):
    predictions: RequestStats
    inference_mode: Literal["direct", "threadpool"]
