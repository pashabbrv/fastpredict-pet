from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from app.model_loader import load_model, predict, predict_raw
from train_model import train_model


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("artifacts") / "model.pkl"
    train_model(path)
    return path


def test_training_creates_artifact(tmp_path: Path) -> None:
    path = tmp_path / "model.pkl"
    metrics = train_model(path)

    assert path.exists()
    assert metrics["accuracy"] >= 0.8
    assert metrics["f1_macro"] >= 0.8


def test_load_model(model_path: Path) -> None:
    model = load_model(model_path)

    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")


def test_predict(model_path: Path) -> None:
    model = load_model(model_path)
    result = predict(model, [5.1, 3.5, 1.4, 0.2])

    assert result["prediction"] == "setosa"
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_raw(model_path: Path) -> None:
    result = predict_raw(
        [5.1, 3.5, 1.4, 0.2],
        model_path,
    )

    assert result["prediction"] == "setosa"
    assert 0.0 <= result["confidence"] <= 1.0


@pytest.mark.parametrize(
    "features",
    [
        [],
        [1.0, 2.0],
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [-1.0, 2.0, 3.0, 4.0],
        [0.0, 2.0, 3.0, 4.0],
        [float("nan"), 2.0, 3.0, 4.0],
        [float("inf"), 2.0, 3.0, 4.0],
        [1e308, 2.0, 3.0, 4.0],
    ],
)
def test_invalid_features(
    model_path: Path,
    features: list[float],
) -> None:
    model = load_model(model_path)

    with pytest.raises(ValueError):
        predict(model, features)


def test_wrong_artifact(tmp_path: Path) -> None:
    path = tmp_path / "model.pkl"
    joblib.dump({"invalid": True}, path)
    with pytest.raises(TypeError, match="Invalid model"):
        load_model(path)


def test_untrained_pipeline(tmp_path: Path) -> None:
    path = tmp_path / "model.pkl"
    joblib.dump(make_pipeline(LogisticRegression()), path)
    with pytest.raises(NotFittedError):
        load_model(path)


@pytest.mark.parametrize("features", [2, 4])
def test_incompatible_classifier(tmp_path: Path, features: int) -> None:
    path = tmp_path / "model.pkl"
    model = make_pipeline(LogisticRegression())
    model.fit(np.array([[1.0] * features, [2.0] * features]), ["a", "b"])
    joblib.dump(model, path)
    with pytest.raises(ValueError, match="four features|Iris classes"):
        load_model(path)


@pytest.mark.parametrize(
    "values",
    [[0.1, 0.1, 0.1], [float("nan"), 0.1, 0.9], [1.1, -0.1, 0], [1.0]],
)
def test_invalid_probabilities(values: list[float]) -> None:
    model = Mock(classes_=["setosa", "versicolor", "virginica"])
    model.predict_proba.return_value = np.array([values])
    with pytest.raises(ValueError, match="probabilit"):
        predict(model, [5.1, 3.5, 1.4, 0.2])
