.PHONY: setup ingest index app mcp test lint format-check docker

PYTHON := uv run python

setup:
	uv sync --extra dev

ingest:
	$(PYTHON) -m astropilote.ingest.run_ingest

index:
	$(PYTHON) -m astropilote.index.build_index

app:
	uv run astropilote

mcp:
	uv run astropilote-mcp

test:
	uv run pytest -v

lint:
	uv run ruff check src tests eval

format-check:
	uv run ruff format --check src tests eval

docker:
	docker compose up --build
