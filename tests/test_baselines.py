import numpy as np
import pytest

from wristbeat.baselines import naive_peak, training_mean
from wristbeat.synth import synthesize
from wristbeat.windows import PPG_FS, cut_windows


@pytest.mark.parametrize("bpm", [45, 72, 120, 180])
def test_naive_peak_finds_heart_rate_without_motion(bpm):
    rec = synthesize(duration_s=20, heart_rate_bpm=bpm, noise=0.3)
    estimate = naive_peak(cut_windows(rec.ppg, PPG_FS))
    assert estimate.shape == rec.window_hr_bpm.shape
    np.testing.assert_allclose(estimate, bpm, atol=2)


def test_naive_peak_follows_steps_when_motion_is_strong():
    rec = synthesize(duration_s=20, heart_rate_bpm=75, step_rate_bpm=110, motion=3)
    np.testing.assert_allclose(naive_peak(cut_windows(rec.ppg, PPG_FS)), 110, atol=2)


def test_naive_peak_stays_in_range():
    noise = np.random.default_rng(0).normal(size=(500, 512))
    estimate = naive_peak(noise)
    assert estimate.min() >= 30
    assert estimate.max() <= 240


def test_training_mean_excludes_the_predicted_subject_and_weights_subjects_equally():
    references = {1: np.full(10, 60.0), 2: np.full(1000, 90.0), 3: np.full(10, 200.0)}
    assert training_mean(references, 3) == 75
    assert training_mean(references | {3: np.zeros(10)}, 3) == 75
