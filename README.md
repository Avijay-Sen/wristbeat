# wristbeat

Research prototype for heart rate estimation from a wrist optical sensor (PPG)
while the wearer is moving. It uses the accelerometer to tell the pulse apart
from motion.

**Status:** the classical estimator is built and tested on people it was not tuned on. A small
neural network and a C version are planned.

## Results so far

Mean absolute error in bpm on 10 held-out people, with parameters tuned on 5 others
([full tables](results/classical_heldout.md)):

| | Classical method | Largest PPG peak | Guess the average |
|---|---|---|---|
| Overall | **5.3** | 18.1 | 18.7 |
| Walking (9 people) | **10.9** | 29.4 | 14.3 |
| Sitting | 4.8 | **2.7** | 32.9 |

- **Overall it clearly beats both baselines**, for all 10 people.
- **Walking is not settled.** It beats guessing the average for only 6 of 9 people.
- **It can lock onto a wrong rate for minutes**, such as double the true rate, often with high
  confidence. One such case is why it loses to the simplest method while sitting.

[docs/design.md](docs/design.md) explains the method and these failures.

See [docs/data.md](docs/data.md) for what the data looks like.
See [PLAN.md](PLAN.md) for the roadmap and [docs/design.md](docs/design.md) for decisions.

## Development

Requires [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make setup
make check        # lint and tests, no dataset needed
make data         # download and convert the dataset (2.7 GB download, about 6 GB of disk)
make check-data   # regenerate results/data_checks.json and the data figures
make baselines    # score the two baselines on the tuning subjects
make tune         # repeat the parameter search
make classical    # score the classical method on the tuning subjects
```

## Data and license

Code is MIT licensed. The project uses the PPG-DaLiA dataset
([10.24432/C53890](https://doi.org/10.24432/C53890)), which is licensed separately
under CC BY 4.0 and is not included here. The figures in `results/` are derived from it.

> A. Reiss, I. Indlekofer, P. Schmidt and K. Van Laerhoven. Deep PPG: Large-Scale Heart Rate
> Estimation with Convolutional Neural Networks. Sensors 19(14), 2019.

This is not a medical device and is not intended for diagnosis or treatment.
