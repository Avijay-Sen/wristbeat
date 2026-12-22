# Kept compatible with GNU Make 3.81, the version macOS ships.
.PHONY: setup lint format test check data check-data baselines tune classical held-out reproduce demo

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

# Downloads 2.7 GB the first time; needs about 6 GB of disk.
data:
	uv run --locked wristbeat data

check-data:
	uv run --locked wristbeat check-data

baselines:
	uv run --locked wristbeat baselines

# One BLAS thread per worker process, so the machine is not oversubscribed.
tune:
	OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --locked wristbeat tune

classical:
	uv run --locked wristbeat classical

# Scores subjects 6-15. Run once, after the parameters are frozen and approved.
held-out:
	uv run --locked wristbeat held-out $(if $(APPROVED),--approved)

# Planned targets fail loudly so they cannot be mistaken for working ones.
reproduce:
	@echo "make reproduce: not implemented yet (Phase 6)" >&2; exit 1

demo:
	@echo "make demo: not implemented yet (Phase 6)" >&2; exit 1
