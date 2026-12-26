# Requirements, evidence and results

Results are for held-out subjects 6-15 unless stated. `tests/test_docs.py` checks the numbers here
and in the README against the files in `results/`.

| ID | Requirement | Code | Test | Result | Status |
|---|---|---|---|---|---|
| R1 | One heart rate every 2 s from an 8 s window, 30-240 bpm | `windows.py`, `classical.py` | `test_r1_one_estimate_per_window_within_range` | Passes | Met |
| R2 | Classical MAE of 11 bpm or less | `classical.py`, `evaluate.py` | `make held-out` | 5.3 bpm (95% interval 4.0 to 6.6) | Met |
| R3 | Classical beats both baselines overall | `baselines.py`, `evaluate.py` | `make held-out` | 5.3 against 18.1 and 18.7 bpm | Met |
| R3 | Classical beats both baselines while walking | same | `make held-out` | 10.9 against 29.4 and 14.3 bpm | Met on average, not secure: 3.4 bpm better than guessing the mean, interval -7.7 to 13.0 |
| R4 | Network tested only on people it never saw | `model.py`, `cnn.py` | `test_r4_...` (three tests) | Passes | Met |
| R5 | Error is lower on the most confident 80% of windows, and the full curve is published | `classical.py`, `evaluate.py` | `make held-out` | 3.9 against 5.3 bpm; [curve](../results/figures/classical_heldout_coverage.png) | Met |
| R6 | C and Python within 1 bpm on 99% of windows | `c/heart_rate.c`, `c_port.py` | `test_r6_c_matches_python_on_synthetic_signals`, `make c-report` | 100% of 64,697 windows (all 15 subjects) | Met |
| R7 | C core: no `malloc`, 64 KB of static RAM or less | `c/heart_rate.h`, `c/Makefile` | `make c-check`, `test_r7_memory_is_static_and_within_64_kb` | 26.5 KB including stack, no allocation | Met, on a desktop compiler |
| R8 | One command regenerates every table and figure | `Makefile` | `make reproduce` | From a fresh clone, every table and figure came out identical; only timings changed | Met |

The tests use synthetic signals, so they show that the code does what it should. Only the
`make` commands that read the dataset measure accuracy.
