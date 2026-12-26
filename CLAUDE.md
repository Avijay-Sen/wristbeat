# Rules for working in this repo

Read `PLAN.md` first. Work one phase at a time: run all tests, commit, summarize
measured results, then stop for review.

## Results and honesty
- Never invent or estimate a result. Every number in the README must come from a file in `results/`.
- Fix random seeds and save the configuration with each result.
- Never change a target to make it pass. Report the real number and explain a miss.
- If results look too good, look for leakage before celebrating.
- Say "heart rate estimation" and "research prototype". Never imply medical or regulatory validation.

## Leakage
- Split by subject, never by window. Neighboring windows overlap by 6 s, so random splits leak data.
- Tune on subjects 1-5 only. Until parameters are frozen in Phase 3, do not plot, score or
  inspect signals from subjects 6-15. Structural checks (lengths, counts, missing data,
  labels against supplied R-peaks) are allowed.
- No future data. Filter and normalize inside each window, never over a whole recording.
  Test that changing future samples leaves past outputs unchanged.
- No silent trimming. If windows and labels disagree in count, report it and explain it.

## Data
- Never commit the dataset. `data/` is ignored. The only exception is the short demo excerpts in `app/`.
- Load pickles only from the official download, convert once to `.npz`, then use that.
- CI must run without the dataset, on synthetic data only.

## Code
- Write the test before the signal processing function, using synthetic signals with a known answer.
- Prefer simple, readable code. Explain each signal processing choice in a short comment
  or in `docs/design.md`.
- Commit in small, descriptive steps. Do not push without asking.

## Commands
- `make setup` installs the locked environment
- `make check` runs lint and tests
- `make data` downloads and converts the dataset; `make check-data` checks it
- `make baselines` scores the two baselines on tuning subjects
- `make tune` repeats the parameter search; `make classical` scores the frozen method on tuning subjects
- `make train-cnn` retrains every network; `make cnn-report` rebuilds the comparison without training
- `make c-check` builds and tests the C core (on this Mac add `SANITIZERS=undefined`); `make c-report` compares it with Python
- `make reproduce` rebuilds everything including training; `make reproduce-quick` uses saved estimates
- `make demo` runs the demo; `make demo-files` rebuilds its excerpts and animation
- `make held-out APPROVED=1` scores subjects 6-15. Only with the user's explicit approval.
- `make format` fixes formatting
