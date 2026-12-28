from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

MAX_FEATURE = float(np.finfo(np.float32).max)

PredictionClass = Literal["setosa", "versicolor", "virginica"]

PositiveFeature = Annotated[
    float,
    Field(gt=0, le=MAX_FEATURE, strict=True, allow_inf_nan=False),
]


class InputData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sepal_length: PositiveFeature = Field(description="Sepal length in centimeters")
    sepal_width: PositiveFeature = Field(description="Sepal width in centimeters")
    petal_length: PositiveFeature = Field(description="Petal length in centimeters")
    petal_width: PositiveFeature = Field(description="Petal width in centimeters")

    def to_features(self) -> list[float]:
        return [
            self.sepal_length,
            self.sepal_width,
            self.petal_length,
            self.petal_width,
        ]


class PredictionResponse(BaseModel):
    prediction: PredictionClass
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
