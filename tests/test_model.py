from pathlib import Path

import pytest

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
    ],
)
def test_invalid_features(
    model_path: Path,
    features: list[float],
) -> None:
    model = load_model(model_path)

    with pytest.raises(ValueError):
        predict(model, features)
