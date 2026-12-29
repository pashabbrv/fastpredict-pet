from collections.abc import Sequence
from numbers import Real
from pathlib import Path
from typing import TypedDict, cast

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from app.schemas import MAX_FEATURE, PredictionClass

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "model.pkl"
SMOKE_FEATURES = (5.1, 3.5, 1.4, 0.2)
IRIS_CLASSES = ("setosa", "versicolor", "virginica")


class Prediction(TypedDict):
    prediction: PredictionClass
    confidence: float


def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    model = joblib.load(model_path)

    if not isinstance(model, Pipeline):
        raise TypeError("Invalid model artifact")

    check_is_fitted(model)
    if getattr(model, "n_features_in_", None) != 4:
        raise ValueError("Expected a classifier with four features")
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Expected a classifier with predict_proba")
    if set(model.classes_) != set(IRIS_CLASSES):
        raise ValueError("Unexpected Iris classes")

    return model


def predict(
    model: Pipeline,
    input_data: Sequence[float],
) -> Prediction:
    if len(input_data) != 4:
        raise ValueError("Exactly 4 features are required")
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in input_data):
        raise ValueError("Features must be real numbers, excluding booleans")
    try:
        features = np.asarray(input_data, dtype=np.float64)
    except OverflowError as exc:
        raise ValueError("Features exceed the supported numeric range") from exc

    if not np.isfinite(features).all() or (features <= 0).any():
        raise ValueError("Features must be finite positive numbers")

    if (features > MAX_FEATURE).any():
        raise ValueError("Features exceed the supported numeric range")

    output = model.predict_proba(features.reshape(1, -1))
    if output.shape != (1, len(model.classes_)):
        raise ValueError("Unexpected probability shape")
    probabilities = output[0]
    if not (
        np.isfinite(probabilities).all()
        and probabilities.min() >= 0
        and probabilities.max() <= 1
        and abs(float(probabilities.sum()) - 1.0) <= 1e-6
    ):
        raise ValueError("Invalid class probabilities")
    class_index = int(np.argmax(probabilities))

    prediction = str(model.classes_[class_index])
    if prediction not in IRIS_CLASSES:
        raise ValueError("Unexpected Iris class")

    return {
        "prediction": cast(PredictionClass, prediction),
        "confidence": float(probabilities[class_index]),
    }


def validate_model(model: Pipeline) -> None:
    predict(model, SMOKE_FEATURES)


def predict_raw(
    input_data: Sequence[float],
    model_path: Path = MODEL_PATH,
) -> Prediction:
    model = load_model(model_path)
    return predict(model, input_data)
