# Kept compatible with GNU Make 3.81, the version macOS ships.
.PHONY: setup lint format test check data check-data baselines tune classical held-out train-cnn cnn-report cnn-controls speed c-check c-report demo-files reports reproduce reproduce-quick demo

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

# Cuts the short excerpts the demo uses and draws the README animation.
demo-files:
	uv run --locked wristbeat demo-files

# R8: rebuilds every table and figure, from the download to the demo, including training.
# It scores subjects 6-15 again, which is safe because the parameters are frozen: the command
# refuses to run with any others. Only timings should change.
reproduce: setup data check-data baselines tune classical
	$(MAKE) held-out APPROVED=1
	$(MAKE) train-cnn cnn-controls speed reports

# The same without the parameter search and training, using the saved network estimates.
reproduce-quick: setup data check-data baselines classical
	$(MAKE) held-out APPROVED=1
	$(MAKE) reports

reports: cnn-report c-report demo-files

# Needs no dataset: short excerpts are included.
demo:
	uv run --locked streamlit run app/demo.py

# The steps above depend on each other's files, so never run them at the same time.
.NOTPARALLEL:
