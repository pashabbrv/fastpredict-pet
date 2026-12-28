ifeq ($(origin MODE), undefined)
MODE := $(or $(INFERENCE_MODE),threadpool)
endif
PORT ?= 8000
CONTAINER_NAME ?= fastpredict-$(PORT)

.PHONY: install train run test lint format typecheck security check docker-build docker-run docker-stop test-load

install:
	poetry install

train:
	poetry run python train_model.py

run: export INFERENCE_MODE = $(MODE)
run: export OMP_NUM_THREADS = 1
run: export OPENBLAS_NUM_THREADS = 1
run: export MKL_NUM_THREADS = 1
run:
	poetry run uvicorn app.main:app --host 127.0.0.1 --port $(PORT) --workers 1 --no-access-log --timeout-graceful-shutdown 10

test:
	poetry run pytest -v

lint:
	poetry run ruff check .

format:
	poetry run ruff format .

typecheck:
	poetry run mypy app train_model.py tests load_test

security:
	poetry run bandit -r app train_model.py load_test

check:
	poetry run ruff check .
	poetry run ruff format --check .
	poetry run mypy app train_model.py tests load_test
	poetry run bandit -r app train_model.py load_test
	poetry run pytest

docker-build:
	docker build -t fastpredict:local .

docker-run:
	docker run -d --name "$(CONTAINER_NAME)" -p 127.0.0.1:$(PORT):8000 -e INFERENCE_MODE=$(MODE) fastpredict:local

docker-stop:
	docker stop --time 15 "$(CONTAINER_NAME)"
	docker rm "$(CONTAINER_NAME)"

test-load:
	poetry run python load_test/check_mode.py $(PORT) $(MODE)
	poetry run python -c "from pathlib import Path; Path('reports').mkdir(exist_ok=True)"
	$(eval REPORT_PREFIX := reports/$(MODE)-$(shell poetry run python -c "from datetime import datetime; print(datetime.now().isoformat(timespec='microseconds').replace(':','').replace('.','-'))"))
	poetry run locust -f load_test/locustfile.py --headless --host http://127.0.0.1:$(PORT) --users 50 --spawn-rate 50 --run-time 60s --reset-stats --stop-timeout 5 --csv "$(REPORT_PREFIX)" --html "$(REPORT_PREFIX).html"
