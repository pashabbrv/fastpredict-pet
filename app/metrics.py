from threading import Lock
from typing import TypedDict


class MetricsSnapshot(TypedDict):
    total_requests: int
    failed_requests: int
    average_response_time_ms: float
    status_codes: dict[int, int]


class RequestMetrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self._total_requests = 0
        self._failed_requests = 0
        self._total_duration_ms = 0.0
        self._status_codes: dict[int, int] = {}

    def record(
        self,
        status_code: int,
        duration_ms: float,
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._total_duration_ms += duration_ms

            if status_code >= 400:
                self._failed_requests += 1

            self._status_codes[status_code] = self._status_codes.get(status_code, 0) + 1

    def snapshot(self) -> MetricsSnapshot:
        with self._lock:
            average = (
                self._total_duration_ms / self._total_requests if self._total_requests else 0.0
            )

            return {
                "total_requests": self._total_requests,
                "failed_requests": self._failed_requests,
                "average_response_time_ms": average,
                "status_codes": self._status_codes.copy(),
            }
