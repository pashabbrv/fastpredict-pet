import argparse

import httpx2


def check_mode(port: int, expected: str) -> None:
    response = httpx2.get(f"http://127.0.0.1:{port}/metrics", timeout=5, trust_env=False)
    response.raise_for_status()
    actual = response.json().get("inference_mode")
    if actual != expected:
        raise SystemExit(f"Expected MODE={expected}, but the server reports {actual!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check inference mode before starting Locust")
    parser.add_argument("port", type=int)
    parser.add_argument("mode", choices=["direct", "threadpool"])
    args = parser.parse_args()
    check_mode(args.port, args.mode)
