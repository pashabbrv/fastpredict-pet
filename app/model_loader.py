from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "model.pkl"


class Prediction(TypedDict):
    prediction: str
    confidence: float


def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    model = joblib.load(model_path)

    if not isinstance(model, Pipeline):
        raise TypeError("Invalid model artifact")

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

    probabilities = model.predict_proba(features.reshape(1, -1))[0]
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
