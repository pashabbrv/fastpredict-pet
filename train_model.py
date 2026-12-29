import os
from collections.abc import Callable
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from app.model_loader import (
    MODEL_PATH,
    SMOKE_FEATURES,
    Prediction,
    load_model,
    predict,
    predict_raw,
    validate_model,
)

# artifacts/model.pkl is trained and served with scikit-learn 1.7.2.
RANDOM_STATE = 42
TEST_SIZE = 0.2


def train_model(model_path: Path = MODEL_PATH) -> dict[str, float]:
    dataset = load_iris()

    X = dataset.data
    y = dataset.target_names[dataset.target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro")),
    }

    save_model(model, model_path)

    return metrics


def save_model(model: Pipeline, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=model_path.parent, prefix=f".{model_path.name}.", suffix=".tmp", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)

    try:
        joblib.dump(model, temporary_path)
        validate_model(load_model(temporary_path))
        os.replace(temporary_path, model_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def benchmark_prediction(
    predict_func: Callable[[], Prediction],
    repetitions: int = 100,
) -> float:
    timings = []

    for _ in range(repetitions):
        start = perf_counter_ns()
        predict_func()
        elapsed = perf_counter_ns() - start

        timings.append(elapsed / 1_000_000)

    return float(median(timings))


def main() -> None:
    metrics = train_model()

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 macro: {metrics['f1_macro']:.4f}")
    print(f"Model saved to: {MODEL_PATH}")

    sample = SMOKE_FEATURES

    model = load_model()

    print(f"Prediction: {predict(model, sample)}")

    raw_latency = benchmark_prediction(lambda: predict_raw(sample))

    cached_latency = benchmark_prediction(lambda: predict(model, sample))

    print(f"Load + prediction: {raw_latency:.4f} ms")
    print(f"Prediction only: {cached_latency:.4f} ms")


if __name__ == "__main__":
    main()
