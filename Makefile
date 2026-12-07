.PHONY: setup lint format typecheck test test-all check run ingest-sample docker-up

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

test:
	uv run pytest -m "not slow"

test-all:
	uv run pytest

check: lint typecheck test

run:
	uv run uvicorn docmind.api.app:app --reload --port 8000

ingest-sample:
	uv run python scripts/ingest_sample.py

docker-up:
	docker compose up --build
