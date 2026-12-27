import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from threading import get_ident
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

import app.main as main_module
from app.model_loader import Prediction, load_model, predict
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


@pytest.mark.parametrize("mode", ["direct", "threadpool"])
def test_inference_execution_mode(
    mode: str,
    api_model_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread_ids: dict[str, int] = {}
    loaded_model = load_model(api_model_path)

    def tracked_load_model() -> Pipeline:
        thread_ids["event_loop"] = get_ident()
        return loaded_model

    def tracked_predict(
        model: Pipeline,
        features: Sequence[float],
    ) -> Prediction:
        thread_ids["inference"] = get_ident()
        return predict(model, features)

    monkeypatch.setenv("INFERENCE_MODE", mode)

    monkeypatch.setattr(
        main_module,
        "load_model",
        tracked_load_model,
    )

    monkeypatch.setattr(
        main_module,
        "predict",
        tracked_predict,
    )

    with TestClient(main_module.app) as client:
        response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    assert response.json()["prediction"] == "setosa"

    if mode == "direct":
        assert thread_ids["inference"] == thread_ids["event_loop"]
    else:
        assert thread_ids["inference"] != thread_ids["event_loop"]


def test_invalid_inference_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFERENCE_MODE", "invalid")

    with (
        pytest.raises(
            ValueError,
            match="INFERENCE_MODE",
        ),
        TestClient(main_module.app),
    ):
        pass


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
    }


def test_health_without_model(client: TestClient) -> None:
    original_model = main_module.app.state.model

    try:
        main_module.app.state.model = None
        response = client.get("/health")
    finally:
        main_module.app.state.model = original_model

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "model_loaded": False,
    }


def test_initial_metrics(client: TestClient) -> None:
    response = client.get("/metrics")

    assert response.status_code == 200

    metrics = response.json()

    assert metrics["total_requests"] == 0
    assert metrics["failed_requests"] == 0
    assert metrics["average_response_time_ms"] == 0.0
    assert metrics["status_codes"] == {}


def test_metrics_record_requests(client: TestClient) -> None:
    assert client.post("/predict", json=VALID_PAYLOAD).status_code == 200
    assert client.post("/predict", json={}).status_code == 422
    assert client.get("/health").status_code == 200

    response = client.get("/metrics")
    metrics = response.json()

    assert response.status_code == 200
    assert metrics["total_requests"] == 3
    assert metrics["failed_requests"] == 1
    assert metrics["average_response_time_ms"] > 0
    assert metrics["status_codes"] == {
        "200": 2,
        "422": 1,
    }


@pytest.mark.parametrize("number", ["NaN", "Infinity", "1e999", "1e308"])
def test_extreme_numbers_return_json(client: TestClient, number: str) -> None:
    response = client.post(
        "/predict",
        content=json.dumps(VALID_PAYLOAD).replace("5.1", number),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "sepal_length"]


def test_predict_without_model(client: TestClient) -> None:
    main_module.app.state.model = None
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 503
    assert response.json() == {"detail": "Model unavailable"}


@pytest.mark.parametrize("mode", ["direct", "threadpool"])
def test_inference_failure(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setenv("INFERENCE_MODE", mode)
    monkeypatch.setattr(main_module, "predict", Mock(side_effect=RuntimeError("private")))
    with TestClient(main_module.app, raise_server_exceptions=False) as client:
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 500
        assert response.json() == {"detail": "Internal server error"}
        assert client.get("/metrics").json()["predictions"]["status_codes"] == {"500": 1}


def test_prediction_metrics_exclude_probes(client: TestClient) -> None:
    client.get("/health")
    client.get("/metrics")
    client.post("/predict", json=VALID_PAYLOAD)
    client.post("/predict", json={})
    metrics = client.get("/metrics").json()
    assert metrics["total_requests"] == 4
    assert metrics["predictions"]["total_requests"] == 2
    assert metrics["predictions"]["failed_requests"] == 1
    assert metrics["predictions"]["status_codes"] == {"200": 1, "422": 1}


def test_health_openapi(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    responses = spec["paths"]["/health"]["get"]["responses"]
    for code, expected in [("200", "ok"), ("503", "unavailable")]:
        ref = responses[code]["content"]["application/json"]["schema"]["$ref"]
        schema = spec["components"]["schemas"][ref.split("/")[-1]]
        assert schema["properties"]["status"]["const"] == expected
