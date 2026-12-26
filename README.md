# wristbeat

Research prototype for heart rate estimation from a wrist optical sensor (PPG)
while the wearer is moving. It uses the accelerometer to tell the pulse apart
from motion.

**Status:** a classical method and a small neural network are built and tested on people they
were not tuned or trained on. The classical method also runs in C, with fixed memory.

## Results so far

Mean absolute error in bpm on the same 10 held-out people
([classical tables](results/classical_heldout.md), [network tables](results/cnn_comparison.md)):

| | Classical + tracking | Network + tracking | Largest PPG peak | Guess the average |
|---|---|---|---|---|
| Overall | 5.3 | **4.1** | 18.1 | 18.7 |
| Walking (9 people) | 10.9 | 10.9 | 29.4 | 14.3 |
| Sitting | 4.8 | **1.6** | 2.7 | 32.9 |

Both methods learned from the same 5 people. Trained on 14 people, the network reaches 3.7.

- **The network wins overall, but narrowly:** 1.2 bpm better, 95% interval 0.1 to 2.2.
- **Tracking over time matters more than the method.** Without it, the network drops to 5.4.
- **Walking is the weak spot for both.** Neither clearly beats guessing the average there.
- **The classical method can lock onto a wrong rate for minutes**, such as double the true
  rate, often with high confidence.
- **The accelerometer helps the classical method while walking, but not the network,** which did
  slightly better without it.
- **The classical method is far smaller:** six tuned numbers against 96,609 parameters.

**C version** ([results](results/c_port.json)): it agrees with Python within 1 bpm on all 64,697
windows and uses 26.5 KB of RAM, with no dynamic memory. This was measured on a desktop, not a
watch.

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
make cnn-report   # rebuild the network comparison from saved estimates
make c-check      # build and test the C version, no dataset needed
make c-report     # compare C with Python on every window, and measure memory
make train-cnn    # retrain every network (about 10 minutes on an Apple GPU)
```

## Data and license

Code is MIT licensed. The project uses the PPG-DaLiA dataset
([10.24432/C53890](https://doi.org/10.24432/C53890)), which is licensed separately
under CC BY 4.0 and is not included here. The figures in `results/` are derived from it.

> A. Reiss, I. Indlekofer, P. Schmidt and K. Van Laerhoven. Deep PPG: Large-Scale Heart Rate
> Estimation with Convolutional Neural Networks. Sensors 19(14), 2019.

This is not a medical device and is not intended for diagnosis or treatment.
