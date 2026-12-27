from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from app.schemas import MAX_FEATURE

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "model.pkl"


class Prediction(TypedDict):
    prediction: str
    confidence: float


def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    model = joblib.load(model_path)

    if not isinstance(model, Pipeline):
        raise TypeError("Invalid model artifact")

    check_is_fitted(model)
    if getattr(model, "n_features_in_", None) != 4 or not hasattr(model, "predict_proba"):
        raise ValueError("Expected a classifier with four features and predict_proba")
    if set(model.classes_) != {"setosa", "versicolor", "virginica"}:
        raise ValueError("Unexpected Iris classes")

    return model


def predict(
    model: Pipeline,
    input_data: Sequence[float],
) -> Prediction:
    features = np.asarray(input_data, dtype=np.float64)

    if features.shape != (4,):
        raise ValueError("Exactly 4 features are required")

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

    return {
        "prediction": str(model.classes_[class_index]),
        "confidence": float(probabilities[class_index]),
    }


def predict_raw(
    input_data: Sequence[float],
    model_path: Path = MODEL_PATH,
) -> Prediction:
    model = load_model(model_path)
    return predict(model, input_data)
