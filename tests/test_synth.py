import numpy as np
import pytest

from wristbeat.synth import synthesize
from wristbeat.windows import ACC_FS, PPG_FS


def peak_bpm(x, fs, low=30, high=240):
    """Naive spectral peak over the heart rate range."""
    x = (x - x.mean()) * np.hanning(len(x))
    freqs = np.fft.rfftfreq(2**17, 1 / fs) * 60
    power = np.abs(np.fft.rfft(x, 2**17))
    band = (freqs >= low) & (freqs <= high)
    return freqs[band][np.argmax(power[band])]


@pytest.mark.parametrize("bpm", [45, 72, 120, 180])
def test_clean_ppg_peaks_at_known_heart_rate(bpm):
    rec = synthesize(duration_s=60, heart_rate_bpm=bpm)
    assert peak_bpm(rec.ppg, PPG_FS) == pytest.approx(bpm, abs=0.5)


def test_sample_counts_and_shapes():
    rec = synthesize(duration_s=20, heart_rate_bpm=70)
    assert rec.ppg.shape == (20 * PPG_FS,)
    assert rec.acc.shape == (20 * ACC_FS, 3)


def test_constant_rate_gives_constant_labels():
    rec = synthesize(duration_s=20, heart_rate_bpm=70)
    # 8 s windows starting every 2 s from 0 to 12 s.
    np.testing.assert_allclose(rec.window_hr_bpm, np.full(7, 70.0))


def test_ramp_labels_are_window_mean():
    # 60 to 120 bpm over 60 s is 1 bpm per second; the first window averages 0-8 s.
    rec = synthesize(duration_s=60, heart_rate_bpm=(60, 120))
    assert rec.window_hr_bpm[0] == pytest.approx(64.0)
    np.testing.assert_allclose(np.diff(rec.window_hr_bpm), 2.0)


def test_ramp_signal_follows_the_labels():
    rec = synthesize(duration_s=60, heart_rate_bpm=(60, 120))
    for i in (0, 13, 26):
        start = i * 2 * PPG_FS
        window = rec.ppg[start : start + 8 * PPG_FS]
        assert peak_bpm(window, PPG_FS) == pytest.approx(rec.window_hr_bpm[i], abs=2)


def test_acceleration_contains_step_rate_and_gravity():
    rec = synthesize(duration_s=60, heart_rate_bpm=70, step_rate_bpm=110, motion=1.0)
    # Vertical axis carries the step rate, the arm-swing axis carries half of it.
    assert peak_bpm(rec.acc[:, 2], ACC_FS) == pytest.approx(110, abs=0.5)
    assert peak_bpm(rec.acc[:, 0], ACC_FS) == pytest.approx(55, abs=0.5)
    assert rec.acc[:, 2].mean() == pytest.approx(1.0, abs=0.05)


def test_strong_motion_fools_a_naive_peak_picker():
    weak = synthesize(duration_s=60, heart_rate_bpm=75, step_rate_bpm=110, motion=0.2)
    strong = synthesize(duration_s=60, heart_rate_bpm=75, step_rate_bpm=110, motion=3.0)
    assert peak_bpm(weak.ppg, PPG_FS) == pytest.approx(75, abs=0.5)
    assert peak_bpm(strong.ppg, PPG_FS) == pytest.approx(110, abs=0.5)


def test_same_seed_repeats_and_other_seed_differs():
    args = dict(duration_s=20, heart_rate_bpm=70, step_rate_bpm=100, motion=1.0, noise=0.5)
    a, b, c = synthesize(**args, seed=1), synthesize(**args, seed=1), synthesize(**args, seed=2)
    np.testing.assert_array_equal(a.ppg, b.ppg)
    np.testing.assert_array_equal(a.acc, b.acc)
    assert not np.array_equal(a.ppg, c.ppg)


def test_noise_level_is_the_added_standard_deviation():
    clean = synthesize(duration_s=60, heart_rate_bpm=70, seed=3)
    noisy = synthesize(duration_s=60, heart_rate_bpm=70, noise=0.5, seed=3)
    assert np.std(noisy.ppg - clean.ppg) == pytest.approx(0.5, rel=0.05)


def test_motion_without_step_rate_is_rejected():
    with pytest.raises(ValueError, match="step_rate_bpm"):
        synthesize(duration_s=20, heart_rate_bpm=70, motion=1.0)
