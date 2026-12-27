.PHONY: install lint format types test check serve ui docker

install:
	uv sync --all-extras

lint:
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .

format:
	uv run --no-sync ruff format .

types:
	uv run --no-sync mypy

test:
	uv run --no-sync pytest -q

check: lint types test

serve:
	uv run --no-sync arxiv-scaled serve

ui:
	uv run --no-sync arxiv-scaled ui

docker:
	docker build -t arxiv-scaled .
