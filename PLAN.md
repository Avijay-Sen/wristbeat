# PLAN: Motion-robust heart rate from a wrist sensor

Working name: `wristbeat` (rename freely)

## 1. What we are building

A heart rate estimator that works on wrist optical sensor (PPG) data while the wearer is moving. It is developed in Python, validated against chest ECG on real human recordings, then ported to C as it would be for a wearable device.

**The problem.** Smartwatches measure pulse with light. Arm movement creates signals in the same frequency range as the heartbeat, so the watch can lock onto footsteps instead of the pulse. We use the accelerometer to tell the two apart.

**One-line pitch for the README** (fill in measured numbers only):
> Estimates heart rate from wrist PPG during daily activity with X bpm mean error across 10 held-out people, using a C core that needs Y KB of RAM.

### Skills this demonstrates

| Skill | Evidence in the repo |
|---|---|
| Biomedical signal processing | Filtering, spectral analysis, motion artifact removal |
| Machine learning | Small model compared fairly with the classical method |
| Embedded-style C | C99 core, no dynamic allocation, memory report |
| Verification and validation | Requirements traced to tests, Bland-Altman analysis |
| Software engineering | Package, CLI, tests, CI, reproducible results |
| Communication | README, interactive demo, honest limitations |

### Out of scope

- Diagnosis, arrhythmia detection or any medical claim
- Custom hardware (optional extension, section 7)
- Beating the state of the art

## 2. Data

**PPG-DaLiA**, UCI Machine Learning Repository, DOI `10.24432/C53890`
https://archive.ics.uci.edu/dataset/495/ppg+dalia

- 15 subjects, CC BY 4.0 (credit the authors), 2.7 GB zip
- Wrist: PPG (called BVP) at 64 Hz, 3-axis acceleration at 32 Hz
- Chest: ECG at 700 Hz, the source of reference heart rate

Rules:
- Never commit the data. Provide a download script and add `data/` to `.gitignore`.
- Read the dataset's readme before writing the loader. Confirm file layout, label windowing (expected: 8 s windows, 2 s step), activity codes and any subject with incomplete data. Record findings in `docs/data.md`.
- If the files are Python pickles, load them only from the official download. Convert once to `.npz` and use that afterwards.

### Published results for context

Mean absolute error (MAE) on this dataset:

| Method | MAE (bpm) | Source |
|---|---|---|
| SpaMa (classical) | 15.6 | Reiss et al. 2019, doi 10.3390/s19143079 |
| SpaMaPlus (classical) | 11.1 | same |
| Best CNN in that paper | 7.65 | same |
| PULSE (attention network) | 4.03 | arXiv 2210.11415 |

Protocols differ between papers, so present these as context, not a leaderboard. Check each number in the original paper before putting it in the README.

## 3. Requirements

Targets are goals, not promises. If one is missed, report the real number and explain why. **Never tune on test subjects or change a target to make it pass.**

| ID | Requirement | Verified by |
|---|---|---|
| R1 | Output one heart rate every 2 s from an 8 s window, range 30-240 bpm | Unit test |
| R2 | Classical method: MAE of 11 bpm or less, averaged over held-out subjects 6-15 | Evaluation report |
| R3 | Classical method beats both baselines (naive spectral peak and training-set mean) overall and while walking, on held-out subjects 6-15 | Evaluation report |
| R4 | ML model evaluated only on subjects it never saw | Split test |
| R5 | Each estimate has a confidence score; MAE on the most confident 80% of windows is lower than on all windows, on held-out subjects 6-15; the full curve is published | Error vs coverage plot |
| R6 | C and Python agree within 1 bpm on at least 99% of windows | Parity test |
| R7 | C core uses no `malloc`; static RAM is 64 KB or less | Build check, size report |
| R8 | One command regenerates every table and figure | `make reproduce` |

## 4. Architecture

```
wristbeat/
├── README.md
├── CLAUDE.md               # rules from section 6
├── PLAN.md
├── Makefile                # setup, data, test, reproduce, demo
├── pyproject.toml
├── src/wristbeat/
│   ├── data.py             # download, load, window
│   ├── synth.py            # synthetic PPG + motion with known heart rate
│   ├── dsp.py              # filter, spectrum, motion suppression
│   ├── track.py            # smooth tracking over time, confidence
│   ├── model.py            # small neural network
│   ├── evaluate.py         # metrics, splits, figures
│   └── cli.py
├── c/                      # C99 core, tests, size report
├── app/                    # interactive demo
├── tests/
├── results/                # committed metrics (JSON) and figures
└── docs/                   # data.md, design.md, traceability.md
```

**Stack:** Python 3.11+, NumPy, SciPy, PyTorch (CPU is enough), pytest, ruff, Streamlit, C99, GitHub Actions.

### Classical algorithm

1. Take 8 s windows: 512 PPG samples at 64 Hz, 256 acceleration samples at 32 Hz. No resampling is needed (step 3).
2. Band-pass 0.5-4 Hz (30-240 bpm) and normalize, inside each window only, so no future samples are used.
3. Hann window, zero-pad PPG to 4096 points and acceleration to 2048 (same bin spacing), FFT. Raw resolution at 512 samples is 7.5 bpm, so padding plus peak interpolation is needed to place the peak precisely. Padding does not separate close peaks: the Hann main lobe is about 30 bpm wide.
4. Compute acceleration spectra and attenuate matching peaks in the PPG spectrum. `docs/design.md` has the method as built.
5. Track the peak over time, limiting implausible jumps. Use past data only, because a watch cannot see the future.
6. Derive confidence from peak dominance and overlap with motion.

**Known hard case:** when step rate, its half or a harmonic is close to heart rate (roughly within 15 bpm, not only equal), suppressing motion also removes the pulse. Test a sweep of separations and discuss it in the README.

## 5. Phases

Work one phase at a time. At the end of each: run all tests, commit, summarize results, then **stop for my review**.

### Phase 0: Setup
- Repo skeleton, tooling, CI, MIT license, `CLAUDE.md`
- **Done when:** CI passes on a trivial test

### Phase 1: Data and synthetic signals
- Synthetic generator: known heart rate, adjustable noise and motion frequency
- Download script, loader, `docs/data.md`
- Plot PPG, acceleration and reference heart rate for one subject from 1-5, resting and walking
- Lag test on resting data from subjects 1-5: error is lowest near zero label shift
- **Done when:** window count matches reference label count for every subject or each mismatch is explained (no silent trimming), the lag test passes, and I have looked at the plots

### Phase 2: Evaluation before algorithms
- Metrics: MAE per subject and per activity, Bland-Altman bias and limits of agreement
- Overall MAE includes transitions between activities, which also get their own row
- Two baselines: naive spectral peak, and always predicting the training-set mean
- Report on subjects 1-5 only (training mean taken from the other four). Subjects 6-15 wait for the Phase 3 freeze
- **Done when:** both baselines have a saved results table

### Phase 3: Classical method
- Implement section 4 one step at a time
- Use subjects 1-5 for tuning. Freeze parameters, then run the method and both baselines on subjects 6-15 once. Report the held-out group separately.
- Ablation: contribution of motion suppression and of tracking
- **Done when:** R1, R2, R3 and R5 have measured results

### Phase 4: Machine learning
- Small 1D CNN, under 100k parameters, on PPG plus acceleration
- Leave-one-subject-out cross-validation, with validation subjects drawn from the training group
- Compare with Phase 3 on the same held-out subjects: error, parameters, inference time
- **Done when:** R4 passes and the README says which method wins where, even if the CNN loses

### Phase 5: C port
- Port the classical method in single-precision C99 with fixed buffers
- Use a small permissively licensed FFT such as KISS FFT and credit it
- Compile with `-Wall -Wextra -Werror`; run tests under address and undefined-behavior sanitizers
- Export test vectors from Python and compare
- **Done when:** R6 and R7 are measured. State that timing is from a desktop unless run on real hardware.

### Phase 6: Demo and presentation
- Streamlit app: choose an activity, see raw signal, spectra before and after motion suppression, and estimate vs ECG
- Bundle a short excerpt with attribution so the demo works without the 2.7 GB download
- README: demo GIF, problem, results table, one key figure, quick start, limitations
- `docs/traceability.md`: requirement → code → test → result
- **Done when:** R8 passes from a fresh clone

**Minimum version worth publishing:** Phases 0-3 plus the README. Phases 4 and 5 can follow as later releases.

## 6. Rules for Claude Code (copied into `CLAUDE.md`, which adds leakage rules and takes precedence)

- Never invent or estimate a result. Every number in the README must come from a file in `results/`.
- Write the test before the signal processing function, using synthetic signals with a known answer.
- CI must run without the dataset, on synthetic data only.
- Split by subject, never by window. Neighboring windows overlap by 6 s, so random splits leak data.
- Fix random seeds and save the configuration with each result.
- Prefer simple, readable code. Explain each signal processing choice in a short comment or `docs/design.md`.
- Commit in small, descriptive steps. Do not push without asking.
- If results look too good, look for leakage before celebrating.
- Say "heart rate estimation" and "research prototype". Never imply medical or regulatory validation.

## 7. Optional extensions

- Run the C core on a microcontroller and measure real latency and memory
- Record live data with an optical sensor such as the MAX30102
- Test on a second dataset without retuning, to check generalization
