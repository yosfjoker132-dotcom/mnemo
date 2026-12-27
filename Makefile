.PHONY: install dev test lint eval serve db-up db-down migrate

install:
	uv pip install -e ".[postgres]"

dev:
	uv pip install -e ".[postgres,dev]"

test:
	pytest -v

lint:
	ruff check src tests
	ruff format --check src tests

eval:
	mnemo eval --mode mock

serve:
	mnemo serve --host 0.0.0.0 --port 8000

db-up:
	docker compose up -d postgres

db-down:
	docker compose down

migrate:
	docker compose exec -T postgres psql -U mnemo -d mnemo < migrations/001_init.sql
