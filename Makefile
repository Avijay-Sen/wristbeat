# Kept compatible with GNU Make 3.81, the version macOS ships.
.PHONY: setup lint format test check data check-data baselines tune classical held-out train-cnn cnn-report cnn-controls speed c-check c-report reproduce demo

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

# Trains every network (about 10 minutes on an Apple GPU) and saves their estimates.
train-cnn:
	uv run --locked wristbeat train-cnn

# Rebuilds the comparison from the saved estimates, without training.
cnn-report:
	uv run --locked wristbeat cnn-report

# Trains networks that should fail, and networks missing one input (about 2 minutes).
cnn-controls:
	uv run --locked wristbeat cnn-controls

# Timings vary between machines and runs.
speed:
	uv run --locked wristbeat speed

# C core: strict warnings, tests, sanitizers and a check for dynamic memory.
# If AddressSanitizer does not work on your Mac: make c-check SANITIZERS=undefined
c-check:
	$(MAKE) -C c all test sanitize no-malloc

# Compares C with Python on every window of all 15 subjects, and measures memory.
c-report:
	uv run --locked wristbeat c-report

# Planned targets fail loudly so they cannot be mistaken for working ones.
reproduce:
	@echo "make reproduce: not implemented yet (Phase 6)" >&2; exit 1

demo:
	@echo "make demo: not implemented yet (Phase 6)" >&2; exit 1
