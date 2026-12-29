from locust import HttpUser, constant_throughput, task

PAYLOAD = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


class PredictionUser(HttpUser):
    wait_time = constant_throughput(10)

    @task
    def predict(self) -> None:
        with self.client.post(
            "/predict",
            json=PAYLOAD,
            name="/predict",
            timeout=5,
            catch_response=True,
        ) as response:
            if response.error is not None:
                response.failure(response.error)
                return

            if response.status_code != 200:
                response.failure(f"Unexpected status: {response.status_code}")
                return

            try:
                result = response.json()
            except ValueError:
                response.failure("Invalid JSON response")
                return

            if not isinstance(result, dict):
                response.failure("Invalid response structure")
                return

            confidence = result.get("confidence")

            if (
                result.get("prediction") != "setosa"
                or isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not 0 <= confidence <= 1
            ):
                response.failure("Invalid prediction")
