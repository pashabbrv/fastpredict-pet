.PHONY: install train test lint format typecheck security check

install:
	poetry install

train:
	poetry run python train_model.py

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