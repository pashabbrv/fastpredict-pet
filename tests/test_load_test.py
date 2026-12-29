from importlib import import_module
from unittest.mock import MagicMock, Mock

import httpx2
import pytest

from load_test.check_mode import check_mode


@pytest.mark.parametrize("actual, expected", [("direct", "direct"), ("threadpool", "threadpool")])
def test_check_mode_accepts_matching_server(
    monkeypatch: pytest.MonkeyPatch, actual: str, expected: str
) -> None:
    request = httpx2.Request("GET", "http://127.0.0.1:8001/metrics")
    response = httpx2.Response(200, json={"inference_mode": actual}, request=request)
    get = Mock(return_value=response)
    monkeypatch.setattr("load_test.check_mode.httpx2.get", get)

    check_mode(8001, expected)
    get.assert_called_once_with(str(request.url), timeout=5, trust_env=False)


def test_check_mode_rejects_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    request = httpx2.Request("GET", "http://127.0.0.1:8000/metrics")
    response = httpx2.Response(200, json={"inference_mode": "direct"}, request=request)
    monkeypatch.setattr("load_test.check_mode.httpx2.get", Mock(return_value=response))
    with pytest.raises(SystemExit, match="Expected MODE=threadpool"):
        check_mode(8000, "threadpool")


@pytest.fixture
def prediction_task(monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.setenv("LOCUST_SKIP_MONKEY_PATCH", "1")
    return import_module("load_test.locustfile").PredictionUser.predict


@pytest.mark.parametrize(
    "status_code, body, error, expected_failure",
    [
        (200, {"prediction": "setosa", "confidence": 0.9}, None, None),
        (200, {"prediction": "virginica", "confidence": 0.9}, None, "Invalid prediction"),
        (200, {"prediction": "setosa", "confidence": 1.1}, None, "Invalid prediction"),
        (200, {"prediction": "setosa", "confidence": True}, None, "Invalid prediction"),
        (503, {}, None, "Unexpected status: 503"),
        (200, [], None, "Invalid response structure"),
        (200, None, None, "Invalid JSON response"),
        (0, {}, TimeoutError("timed out"), "transport"),
        (0, {}, ConnectionRefusedError("connection refused"), "transport"),
    ],
)
def test_locust_prediction_task(
    prediction_task: object,
    status_code: int,
    body: object,
    error: Exception | None,
    expected_failure: str | None,
) -> None:
    response = MagicMock(status_code=status_code, error=error)
    if body is None:
        response.json.side_effect = ValueError("Invalid JSON")
    else:
        response.json.return_value = body
    user = Mock()
    user.client.post.return_value.__enter__ = Mock(return_value=response)
    user.client.post.return_value.__exit__ = Mock(return_value=False)

    assert callable(prediction_task)
    prediction_task(user)

    if expected_failure == "transport":
        response.failure.assert_called_once_with(error)
        response.json.assert_not_called()
    elif expected_failure is not None:
        response.failure.assert_called_once_with(expected_failure)
    else:
        response.failure.assert_not_called()
