# wristbeat

Research prototype for heart rate estimation from a wrist optical sensor (PPG)
while the wearer is moving. It uses the accelerometer to tell the pulse apart
from motion.

**Status:** data loading, checks, metrics and two simple baselines. There is no motion-robust
estimator yet. Baseline results on the tuning subjects are in
[results/baselines_tuning.md](results/baselines_tuning.md). See [docs/data.md](docs/data.md) for what the data looks like.
See [PLAN.md](PLAN.md) for the roadmap and [docs/design.md](docs/design.md) for decisions.

## Development

Requires [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make setup
make check        # lint and tests, no dataset needed
make data         # download and convert the dataset (2.7 GB download, about 6 GB of disk)
make check-data   # regenerate results/data_checks.json and the data figures
make baselines    # score the two baselines on the tuning subjects
```

## Data and license

Code is MIT licensed. The project uses the PPG-DaLiA dataset
([10.24432/C53890](https://doi.org/10.24432/C53890)), which is licensed separately
under CC BY 4.0 and is not included here. The figures in `results/` are derived from it.

> A. Reiss, I. Indlekofer, P. Schmidt and K. Van Laerhoven. Deep PPG: Large-Scale Heart Rate
> Estimation with Convolutional Neural Networks. Sensors 19(14), 2019.

This is not a medical device and is not intended for diagnosis or treatment.
