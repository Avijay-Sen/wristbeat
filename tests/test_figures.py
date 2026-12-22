import numpy as np

from wristbeat.data import Recording
from wristbeat.evaluate import Scored, markdown_table, summarize
from wristbeat.figures import activity_figure, bland_altman_figure, lag_figure, signals_figure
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


def test_results_table_and_figures(tmp_path):
    reference = np.full(4, 70.0)
    activity = np.array([0, 1, 1, 7])
    scored = {
        "A": {1: Scored(reference + 2, reference, activity)},
        "B": {1: Scored(reference - 30, reference, activity)},
    }
    methods = {name: summarize(s) for name, s in scored.items()}
    table = markdown_table(methods)
    assert "| **Overall, mean of subjects** | **2.0** | **30.0** |" in table
    assert "| Walking | 2.0 | 30.0 |" in table
    assert "| Bias | +2.0 | -30.0 |" in table
    bland_altman_figure(scored, methods, tmp_path / "ba.png")
    activity_figure(methods, tmp_path / "activity.png")
    assert (tmp_path / "ba.png").exists()
    assert (tmp_path / "activity.png").exists()
