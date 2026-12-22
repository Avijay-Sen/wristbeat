import numpy as np

from wristbeat.data import Recording
from wristbeat.figures import lag_figure, signals_figure
from wristbeat.synth import synthesize


def test_figures_are_written(tmp_path):
    synthetic = synthesize(duration_s=120, heart_rate_bpm=70, step_rate_bpm=110, motion=1)
    rec = Recording(
        ppg=synthetic.ppg,
        acc=synthetic.acc,
        activity=np.repeat([1, 7], 240),
        hr_bpm=synthetic.window_hr_bpm,
        rpeaks=np.array([]),
        n_ecg=0,
        chest_motion=np.array([]),
    )
    signals_figure(rec, 0, tmp_path / "a" / "signals.png")
    lags = np.arange(-2, 3)
    lag_figure(lags, {1: np.abs(lags) + 1.0, 2: np.abs(lags) + 2.0}, tmp_path / "lag.png")
    assert (tmp_path / "a" / "signals.png").stat().st_size > 0
    assert (tmp_path / "lag.png").stat().st_size > 0
