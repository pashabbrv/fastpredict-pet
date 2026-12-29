import json
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, get_ident
from unittest.mock import Mock

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import app.main as main_module
from app.model_loader import Prediction, load_model, predict
from train_model import train_model

PREDICTION_SAMPLES = [
    ([5.1, 3.5, 1.4, 0.2], "setosa"),
    ([6.0, 2.9, 4.5, 1.5], "versicolor"),
    ([6.5, 3.0, 5.8, 2.2], "virginica"),
]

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


@pytest.mark.parametrize("features, expected", PREDICTION_SAMPLES)
def test_predict_success(client: TestClient, features: list[float], expected: str) -> None:
    model = main_module.app.state.model
    probabilities = model.predict_proba([features])[0]
    index = list(model.classes_).index(expected)
    response = client.post("/predict", json=dict(zip(VALID_PAYLOAD, features, strict=True)))

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == expected
    assert result["confidence"] == pytest.approx(float(probabilities[index]))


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
    loader = Mock(wraps=joblib.load)
    monkeypatch.setattr(joblib, "load", loader)
    monkeypatch.setattr(main_module, "load_model", lambda: load_model(api_model_path))

    with TestClient(main_module.app) as client:
        for _ in range(5):
            response = client.post("/predict", json=VALID_PAYLOAD)
            assert response.status_code == 200

        loader.assert_called_once_with(api_model_path)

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


def test_startup_rejects_incompatible_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scaler = StandardScaler().fit([[1.0] * 4, [2.0] * 4, [3.0] * 4])
    classifier = LogisticRegression().fit(
        [[1.0] * 3, [2.0] * 3, [3.0] * 3], ["setosa", "versicolor", "virginica"]
    )
    path = tmp_path / "model.pkl"
    joblib.dump(Pipeline([("scaler", scaler), ("classifier", classifier)]), path)

    assert load_model(path).n_features_in_ == 4
    monkeypatch.setattr(main_module, "load_model", lambda: load_model(path))
    with pytest.raises(ValueError, match="expecting 3 features"), TestClient(main_module.app):
        pass


@pytest.mark.parametrize("features, expected", PREDICTION_SAMPLES)
@pytest.mark.parametrize("mode", ["direct", "threadpool"])
def test_checked_in_artifact(
    monkeypatch: pytest.MonkeyPatch, features: list[float], expected: str, mode: str
) -> None:
    monkeypatch.setenv("INFERENCE_MODE", mode)
    with TestClient(main_module.app) as client:
        model = main_module.app.state.model
        probabilities = model.predict_proba([features])[0]
        index = list(model.classes_).index(expected)
        response = client.post("/predict", json=dict(zip(VALID_PAYLOAD, features, strict=True)))
        assert response.status_code == 200
        assert response.json()["prediction"] == expected
        assert response.json()["confidence"] == pytest.approx(float(probabilities[index]))


def test_health_responds_while_threadpool_predicts(
    api_model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = Event()
    release = Event()

    def delayed_predict(model: Pipeline, features: Sequence[float]) -> Prediction:
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("Test did not release prediction")
        return predict(model, features)

    monkeypatch.setenv("INFERENCE_MODE", "threadpool")
    monkeypatch.setattr(main_module, "load_model", lambda: load_model(api_model_path))
    monkeypatch.setattr(main_module, "predict", delayed_predict)

    with TestClient(main_module.app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        prediction = pool.submit(client.post, "/predict", json=VALID_PAYLOAD)
        try:
            assert started.wait(timeout=5)
            health = pool.submit(client.get, "/health").result(timeout=5)
            assert health.status_code == 200
            assert not prediction.done()
        finally:
            release.set()
        assert prediction.result(timeout=5).status_code == 200


def test_metrics_with_root_path(api_model_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_module, "load_model", lambda: load_model(api_model_path))
    with TestClient(main_module.app, root_path="/api") as client:
        assert client.post("/api/predict", json=VALID_PAYLOAD).status_code == 200
        assert client.post("/api/predict", json={}).status_code == 422
        assert client.get("/api/health").status_code == 200
        stats = client.get("/api/metrics").json()
        assert stats["total_requests"] == 3
        assert stats["predictions"]["total_requests"] == 2
        assert stats["predictions"]["status_codes"] == {"200": 1, "422": 1}


def test_middleware_converts_ns_to_ms(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([1_000_000_000, 1_003_000_000])
    monkeypatch.setattr(main_module, "perf_counter_ns", lambda: next(ticks))
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200

    stats = main_module.app.state.metrics.snapshot()
    predictions = main_module.app.state.prediction_metrics.snapshot()
    assert stats["average_response_time_ms"] == 3.0
    assert predictions["average_response_time_ms"] == 3.0


def test_prediction_openapi(client: TestClient) -> None:
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    assert set(schemas["PredictionResponse"]["properties"]["prediction"]["enum"]) == {
        "setosa",
        "versicolor",
        "virginica",
    }
    for field in schemas["InputData"]["properties"].values():
        assert "centimeters" in field["description"]
