.PHONY: setup lint format typecheck test test-all test-e2e web check run ingest-sample docker-up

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
	uv run pytest -m "not slow and not e2e"

test-all:
	uv run pytest

check: lint typecheck test

web:
	cd web && npm ci && npm test && npm run build

test-e2e: web
	uv run --group e2e pytest -m e2e

run:
	uv run uvicorn docmind.api.app:app --reload --port 8000

ingest-sample:
	uv run python scripts/ingest_sample.py

docker-up:
	docker compose up --build
