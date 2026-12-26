# wristbeat

[![CI](https://github.com/Avijay-Sen/wristbeat/actions/workflows/ci.yml/badge.svg)](https://github.com/Avijay-Sen/wristbeat/actions/workflows/ci.yml)

Estimates heart rate from a wrist optical sensor during daily activity, with **5.3 bpm mean error
across 10 held-out people**, using a C core that needs **26.5 KB of RAM**. A small neural network
followed by the same tracking step lowers the error to 4.1 bpm.

This is a research prototype, not a medical device.

![A walking excerpt: the wrist estimate follows the ECG reference](results/figures/demo.gif)

*A walking excerpt from the person with the middle walking error, chosen by rule. The demo also
includes the worst case, where the method fails.*

## The problem

A smartwatch measures pulse with light (PPG). Arm movement disturbs that light at frequencies
close to the heartbeat, so a watch can lock onto footsteps instead of the pulse. An accelerometer
shows which frequencies come from movement.

The classical method:

1. takes the spectrum of the last 8 s of PPG and acceleration;
2. weakens PPG frequencies that also appear in the acceleration;
3. tracks the most likely heart rate over time, using past data only;
4. reports a heart rate and a confidence every 2 s.

## Results

Mean absolute error in bpm against chest ECG, on the 10 people (subjects 6-15) that neither method
learned from:

| | Classical + tracking | Network + tracking | Largest PPG peak | Guess the average |
|---|---|---|---|---|
| Overall | 5.3 | **4.1** | 18.1 | 18.7 |
| Walking (9 people) | 10.9 | 10.9 | 29.4 | 14.3 |
| Sitting | 4.8 | **1.6** | 2.7 | 32.9 |
| 95% limits of agreement | -20.7 to +21.2 | -17.4 to +17.8 | -65.5 to +37.1 | -39.8 to +48.0 |

The last row is the range expected to hold about 95% of single errors. It is wide: a low average
hides occasional large mistakes.

Both methods learned from the same 5 people. Trained on 14 people, the network reaches 3.7.

![Error by activity for the classical method and the network](results/figures/cnn_activity.png)

- **The network wins overall, but narrowly:** 1.2 bpm better, 95% interval 0.1 to 2.2.
- **Tracking matters more than the method.** Without it, the network's error is 5.4 and the
  classical method's is 11.7.
- **The accelerometer helps less than expected.** Without motion suppression, the classical
  method's error is 5.8 instead of 5.3. The network did slightly better without acceleration.
- **The classical confidence is honest on average.** It is meant to be the chance of being within
  5 bpm: it averages 71%, and 74% of windows are. Keeping the most confident 80% of windows lowers
  the error from 5.3 to 3.9.
- **The network's confidence is too high.** With tracking it averages 90%, but 82% are within
  5 bpm. When it says about 76%, it is right 46% of the time.
- **The classical method is far smaller:** six tuned numbers against 96,609 parameters.
- **The C version matches Python** within 1 bpm on all 64,697 windows, without dynamic memory.

Full tables: [classical](results/classical_heldout.md), [network](results/cnn_comparison.md),
[C version](results/c_port.json). [docs/traceability.md](docs/traceability.md) links each
requirement to its code, test and result.

### Published results, for context

These papers use the same dataset but different protocols, so this is not a ranking.

| Method | MAE (bpm) | Source |
|---|---|---|
| SpaMa (classical) | 15.56 | [Reiss et al. 2019](https://doi.org/10.3390/s19143079) |
| SpaMaPlus (classical) | 11.06 | same |
| Average of 7 CNNs | 7.65 | same |
| PULSE (attention network) | 4.44, or 4.03 with post-processing | [Kasnesis et al. 2022](https://arxiv.org/abs/2210.11415) |
| This project, network + tracking | 3.8 | [results](results/cnn_comparison.json) |

For this table only, our network is tested on all 15 people, each time trained on the other 14.
Subjects 1-5 also shaped its design, which may flatter it slightly. All rows average the error of
each person first. The papers differ in how they train and choose models.

## Limitations

- **Walking is not solved.** Neither method clearly beats guessing the average heart rate there.
  Both are 3.4 bpm better on average, but the 95% intervals include zero (-7.7 to 13.0 for the
  classical method, -3.9 to 10.3 for the network).
- **The classical method can follow a wrong rate for minutes, with high confidence.** It read
  about double the true rate for one person sitting, and was 44.6 bpm off for another walking.
- **It is hardest when steps and heartbeat have similar rates.** Suppressing motion then weakens
  the pulse too.
- **Only 15 people, one device and one dataset.** Ten test people give wide uncertainty.
- **The people are not representative.** They were 21 to 55 years old, without cardiovascular
  disease, and had skin types II to IV on the six-step Fitzpatrick scale. Optical sensors can
  behave differently on darker skin, which this data cannot test.
- **The PPG runs about 1.3 s behind the ECG** in this dataset. We document this and do not
  correct for it.
- **Nothing was measured on a watch.** Memory and timing come from a desktop computer.
- A real medical device would need far more: a larger and more varied group of people, tests on
  the final hardware, risk management and regulatory review.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and `make`. The demo and tests need no dataset.

```bash
git clone https://github.com/Avijay-Sen/wristbeat.git
cd wristbeat
make setup
make demo         # interactive demo in the browser
make check        # lint and tests
make c-check      # build and test the C version (needs a C compiler)
```

To rebuild every table and figure (2.7 GB download, about 6 GB of disk):

```bash
make reproduce         # everything, including training (about 18 minutes on an Apple GPU)
make reproduce-quick   # skips the parameter search and training, uses saved network estimates
```

The [Makefile](Makefile) lists the individual steps.

## Where things are

| Path | Contents |
|---|---|
| [src/wristbeat/](src/wristbeat) | Python: data, classical method, network, evaluation |
| [c/](c) | C99 version, its tests and [KISS FFT](c/third_party/kissfft) |
| [app/](app) | Interactive demo and its short excerpts |
| [results/](results) | Every measured number, with its settings |
| [docs/design.md](docs/design.md) | Decisions, failures and what was learned |
| [docs/data.md](docs/data.md) | What is in the dataset, and its quirks |
| [PLAN.md](PLAN.md) | The original plan and requirements |

## Data and license

Code is MIT licensed. The project uses PPG-DaLiA
([10.24432/C53890](https://doi.org/10.24432/C53890)), licensed under CC BY 4.0. The full dataset is
not included. `app/excerpts.npz` holds nine excerpts of about 4 minutes, cut from it and reduced to
wrist PPG, wrist acceleration and heart rate. The figures and tables in `results/` are derived
from it. The C version uses KISS FFT (BSD-3-Clause).

> A. Reiss, I. Indlekofer, P. Schmidt and K. Van Laerhoven. Deep PPG: Large-Scale Heart Rate
> Estimation with Convolutional Neural Networks. Sensors 19(14), 2019.
