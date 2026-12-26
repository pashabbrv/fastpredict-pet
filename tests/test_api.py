from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.model_loader import load_model
from train_model import train_model

VALID_PAYLOAD = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


@pytest.fixture(scope="module")
def api_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("api_artifacts") / "model.pkl"
    train_model(path)
    return path


@pytest.fixture
def client(
    api_model_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    monkeypatch.setattr(
        main_module,
        "load_model",
        lambda: load_model(api_model_path),
    )

    with TestClient(main_module.app) as test_client:
        yield test_client


def test_predict_success(client: TestClient) -> None:
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == "setosa"
    assert 0.0 <= result["confidence"] <= 1.0


@pytest.mark.parametrize(
    "changes",
    [
        {"sepal_length": -1.0},
        {"sepal_width": 0.0},
        {"sepal_width": "3.5"},
        {"petal_width": False},
        {"petal_length": [1.4]},
        {"sepal_length": None},
        {"unknown": 10},
    ],
)
def test_invalid_input(
    client: TestClient,
    changes: dict[str, object],
) -> None:
    payload = {**VALID_PAYLOAD, **changes}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_missing_feature(client: TestClient) -> None:
    payload = VALID_PAYLOAD.copy()
    del payload["petal_width"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_model_loaded_once(
    api_model_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = Mock(return_value=load_model(api_model_path))

    monkeypatch.setattr(main_module, "load_model", loader)

    with TestClient(main_module.app) as client:
        for _ in range(5):
            response = client.post("/predict", json=VALID_PAYLOAD)
            assert response.status_code == 200

        loader.assert_called_once()

    assert not hasattr(main_module.app.state, "model")


def test_startup_without_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main_module,
        "load_model",
        lambda: load_model(tmp_path / "missing.pkl"),
    )

    with pytest.raises(FileNotFoundError), TestClient(main_module.app):
        pass
