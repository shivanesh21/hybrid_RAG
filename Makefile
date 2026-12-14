UV ?= uv

.PHONY: install test lint format typecheck check

install:
	$(UV) sync --extra dev

test:
	$(UV) run pytest

lint:
	$(UV) run ruff check src tests

format:
	$(UV) run black src tests

typecheck:
	$(UV) run mypy src/hybrid_rag

check: lint typecheck test
