from dataclasses import replace

import numpy as np
import pytest

from wristbeat.classical import FROZEN, estimate, pulse_score
from wristbeat.synth import synthesize
from wristbeat.windows import ACC_FS, PPG_FS, cut_windows


def run(rec, params=FROZEN, **kwargs):
    return estimate(cut_windows(rec.ppg, PPG_FS), cut_windows(rec.acc, ACC_FS), params, **kwargs)


@pytest.mark.parametrize("bpm", [45, 72, 120, 180])
def test_finds_heart_rate_without_motion(bpm):
    rec = synthesize(duration_s=60, heart_rate_bpm=bpm, noise=0.3)
    bpm_out, _ = run(rec)
    np.testing.assert_allclose(bpm_out, bpm, atol=2)


def test_r1_one_estimate_per_window_within_range():
    rng = np.random.default_rng(0)
    ppg, acc = rng.normal(size=(300, 512)), rng.normal(size=(300, 256, 3))
    bpm, confidence = estimate(ppg, acc)
    assert bpm.shape == confidence.shape == (300,)
    assert np.isfinite(bpm).all()
    assert bpm.min() >= 30
    assert bpm.max() <= 240
    assert confidence.min() >= 0
    assert confidence.max() <= 1


def test_flat_signals_give_finite_output():
    bpm, confidence = estimate(np.zeros((5, 512)), np.zeros((5, 256, 3)))
    assert np.isfinite(bpm).all()
    assert (confidence < 0.2).all()


def test_ignores_motion_as_strong_as_the_pulse():
    rec = synthesize(60, heart_rate_bpm=75, step_rate_bpm=115, motion=1, noise=0.3)
    bpm, _ = run(rec)
    np.testing.assert_allclose(bpm[5:], 75, atol=5)
    unsuppressed, _ = run(rec, replace(FROZEN, suppression=0), tracking=False)
    assert np.abs(unsuppressed - 75).mean() > 20


def test_known_limit_motion_twice_the_pulse_from_the_start_wins():
    # Suppression weakens a peak but cannot remove it, and there is no history to lean on.
    rec = synthesize(60, heart_rate_bpm=75, step_rate_bpm=115, motion=2, noise=0.3)
    bpm, _ = run(rec)
    np.testing.assert_allclose(bpm[5:], 115, atol=5)


def test_suppression_lowers_the_step_rate_and_not_the_pulse():
    rec = synthesize(60, heart_rate_bpm=75, step_rate_bpm=115, motion=2)
    windows = cut_windows(rec.ppg, PPG_FS), cut_windows(rec.acc, ACC_FS)
    bpm, before = pulse_score(*windows, replace(FROZEN, suppression=0))
    _, after = pulse_score(*windows, FROZEN)
    pulse, step = np.abs(bpm - 75).argmin(), np.abs(bpm - 115).argmin()
    ratio_before = (before[:, pulse] / before[:, step]).mean()
    ratio_after = (after[:, pulse] / after[:, step]).mean()
    assert ratio_after > 1.5 * ratio_before


def test_estimates_use_only_past_windows():
    rec = synthesize(60, heart_rate_bpm=(70, 100), step_rate_bpm=110, motion=1, noise=0.5)
    ppg, acc = cut_windows(rec.ppg, PPG_FS), cut_windows(rec.acc, ACC_FS)
    full = estimate(ppg, acc)
    start = estimate(ppg[:15], acc[:15])
    np.testing.assert_allclose(full[0][:15], start[0], rtol=1e-6)
    np.testing.assert_allclose(full[1][:15], start[1], rtol=1e-6)


def test_tracking_rides_through_a_short_artifact():
    rec = synthesize(80, heart_rate_bpm=70, noise=0.2)
    ppg = rec.ppg.copy()
    t = np.arange(8 * PPG_FS) / PPG_FS
    ppg[40 * PPG_FS : 48 * PPG_FS] += 6 * np.cos(2 * np.pi * 150 / 60 * t)
    windows = cut_windows(ppg, PPG_FS), cut_windows(rec.acc, ACC_FS)
    tracked, _ = estimate(*windows)
    untracked, _ = estimate(*windows, tracking=False)
    assert np.abs(untracked - 70).max() > 50
    assert np.abs(tracked - 70).max() < 10


def test_confidence_is_lower_for_noise_than_for_a_clear_pulse():
    clear = run(synthesize(60, heart_rate_bpm=70, noise=0.1))[1].mean()
    noisy = run(synthesize(60, heart_rate_bpm=70, noise=20))[1].mean()
    assert noisy < clear - 0.2
