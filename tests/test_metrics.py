from concurrent.futures import ThreadPoolExecutor

from app.metrics import RequestMetrics


def test_metrics_thread_safety() -> None:
    metrics = RequestMetrics()

    def record_request(index: int) -> None:
        metrics.record(
            status_code=200 if index % 2 == 0 else 500,
            duration_ms=2.0,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(record_request, range(1000)))

    snapshot = metrics.snapshot()

    assert snapshot["total_requests"] == 1000
    assert snapshot["failed_requests"] == 500
    assert snapshot["average_response_time_ms"] == 2.0
    assert snapshot["status_codes"] == {
        200: 500,
        500: 500,
    }


def test_metrics_snapshot_isolated() -> None:
    metrics = RequestMetrics()
    metrics.record(status_code=200, duration_ms=1.0)

    snapshot = metrics.snapshot()
    snapshot["status_codes"][200] = 100

    assert metrics.snapshot()["status_codes"][200] == 1


def test_average_uses_all_request_durations() -> None:
    metrics = RequestMetrics()
    for duration_ms in (1.0, 3.0, 11.0):
        metrics.record(status_code=200, duration_ms=duration_ms)
    assert metrics.snapshot()["average_response_time_ms"] == 5.0
