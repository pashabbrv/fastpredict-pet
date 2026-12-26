from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

PositiveFeature = Annotated[
    float,
    Field(gt=0, strict=True, allow_inf_nan=False),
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
    status: str
    model_loaded: bool


class MetricsResponse(BaseModel):
    total_requests: int
    failed_requests: int
    average_response_time_ms: float
    status_codes: dict[int, int]
    inference_mode: str
