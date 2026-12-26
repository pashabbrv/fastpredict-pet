.PHONY: install train run test lint format typecheck security check

install:
	poetry install

train:
	poetry run python train_model.py

run:
	poetry run uvicorn app.main:app --host 127.0.0.1 --port 8000

test:
	poetry run pytest -v

lint:
	poetry run ruff check .

format:
	poetry run ruff format .

typecheck:
	poetry run mypy app train_model.py tests

security:
	poetry run bandit -r app train_model.py

check:
	poetry run ruff check .
	poetry run ruff format --check .
	poetry run mypy app train_model.py tests
	poetry run bandit -r app train_model.py
	poetry run pytest