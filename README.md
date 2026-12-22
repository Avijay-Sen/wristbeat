# wristbeat

Research prototype for heart rate estimation from a wrist optical sensor (PPG)
while the wearer is moving. It uses the accelerometer to tell the pulse apart
from motion.

**Status:** project setup only. There is no estimator and there are no results yet.
See [PLAN.md](PLAN.md) for the roadmap and [docs/design.md](docs/design.md) for decisions.

## Development

Requires [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make setup
make check
```

## Data and license

Code is MIT licensed. The project will use the PPG-DaLiA dataset
([10.24432/C53890](https://doi.org/10.24432/C53890)), which is licensed separately
under CC BY 4.0 and is not included here.

This is not a medical device and is not intended for diagnosis or treatment.
