from pathlib import Path
from typing import cast
from unittest.mock import Mock

import joblib
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import train_model as training_module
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
    "features, message",
    [
        ([], "Exactly 4 features are required"),
        ([1.0, 2.0], "Exactly 4 features are required"),
        ([1.0, 2.0, 3.0, 4.0, 5.0], "Exactly 4 features are required"),
        ([-1.0, 2.0, 3.0, 4.0], "Features must be finite positive numbers"),
        ([0.0, 2.0, 3.0, 4.0], "Features must be finite positive numbers"),
        ([float("nan"), 2.0, 3.0, 4.0], "Features must be finite positive numbers"),
        ([float("inf"), 2.0, 3.0, 4.0], "Features must be finite positive numbers"),
        ([1e308, 2.0, 3.0, 4.0], "Features exceed the supported numeric range"),
        ([True, 2.0, 3.0, 4.0], "Features must be real numbers"),
        (["5.1", 2.0, 3.0, 4.0], "Features must be real numbers"),
        ([np.bool_(True), 2.0, 3.0, 4.0], "Features must be real numbers"),
    ],
)
def test_invalid_features(features: list[object], message: str) -> None:
    model = Mock()
    with pytest.raises(ValueError, match=message):
        predict(model, cast(list[float], features))
    model.predict_proba.assert_not_called()


@pytest.mark.parametrize("value", [True, "5.1"])
def test_predict_raw_rejects_coerced_values(model_path: Path, value: object) -> None:
    with pytest.raises(ValueError, match="Features must be real numbers"):
        predict_raw(cast(list[float], [value, 3.5, 1.4, 0.2]), model_path)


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


@pytest.mark.parametrize(
    "features, labels, message",
    [
        (2, ["setosa", "versicolor", "virginica"], "Expected a classifier with four features"),
        (4, ["a", "b", "c"], "Unexpected Iris classes"),
    ],
)
def test_incompatible_classifier(
    tmp_path: Path, features: int, labels: list[str], message: str
) -> None:
    path = tmp_path / "model.pkl"
    model = make_pipeline(LogisticRegression())
    model.fit(np.array([[1.0] * features, [2.0] * features, [3.0] * features]), labels)
    joblib.dump(model, path)
    with pytest.raises(ValueError, match=message):
        load_model(path)


def test_classifier_without_predict_proba(tmp_path: Path) -> None:
    path = tmp_path / "model.pkl"
    model = make_pipeline(LinearSVC())
    model.fit([[1.0] * 4, [2.0] * 4, [3.0] * 4], ["setosa", "versicolor", "virginica"])
    joblib.dump(model, path)
    with pytest.raises(ValueError, match="Expected a classifier with predict_proba"):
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


def test_atomic_save_preserves_previous_model_on_write_error(
    tmp_path: Path, model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.pkl"
    original = model_path.read_bytes()
    path.write_bytes(original)

    def interrupted_dump(model: object, destination: Path) -> None:
        destination.write_bytes(b"partial artifact")
        raise OSError("No space left on device")

    monkeypatch.setattr(training_module.joblib, "dump", interrupted_dump)
    with pytest.raises(OSError, match="No space left"):
        train_model(path)

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    assert predict(load_model(path), [5.1, 3.5, 1.4, 0.2])["prediction"] == "setosa"


def test_atomic_save_rejects_invalid_temporary_model(
    tmp_path: Path, model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.pkl"
    original = model_path.read_bytes()
    path.write_bytes(original)
    dump = joblib.dump
    monkeypatch.setattr(training_module.joblib, "dump", lambda model, dest: dump({}, dest))

    with pytest.raises(TypeError, match="Invalid model artifact"):
        train_model(path)

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_save_replaces_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "model.pkl"
    path.write_bytes(b"old artifact")
    train_model(path)
    assert predict(load_model(path), [5.1, 3.5, 1.4, 0.2])["prediction"] == "setosa"
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_save_rejects_pipeline_failing_trial_inference(
    tmp_path: Path, model_path: Path
) -> None:
    path = tmp_path / "model.pkl"
    original = model_path.read_bytes()
    path.write_bytes(original)

    scaler = StandardScaler().fit([[1.0] * 4, [2.0] * 4, [3.0] * 4])
    classifier = LogisticRegression().fit(
        [[1.0] * 3, [2.0] * 3, [3.0] * 3], ["setosa", "versicolor", "virginica"]
    )
    incompatible = Pipeline([("scaler", scaler), ("classifier", classifier)])
    with pytest.raises(ValueError, match="expecting 3 features"):
        training_module.save_model(incompatible, path)

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
