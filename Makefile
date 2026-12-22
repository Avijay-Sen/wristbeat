# Kept compatible with GNU Make 3.81, the version macOS ships.
.PHONY: setup lint format test check data reproduce demo

setup:
	uv sync --locked

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

format:
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

test:
	uv run --locked pytest

check: lint test

# Planned targets fail loudly so they cannot be mistaken for working ones.
data:
	@echo "make data: not implemented yet (Phase 1)" >&2; exit 1

reproduce:
	@echo "make reproduce: not implemented yet (Phase 6)" >&2; exit 1

demo:
	@echo "make demo: not implemented yet (Phase 6)" >&2; exit 1
