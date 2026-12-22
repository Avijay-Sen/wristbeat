import numpy as np
import pytest

from wristbeat.synth import synthesize
from wristbeat.windows import ACC_FS, PPG_FS, count_windows, cut_windows, window_activity


@pytest.mark.parametrize(
    ("seconds", "expected"), [(0, 0), (7.5, 0), (8, 1), (9.5, 1), (10, 2), (60, 27)]
)
def test_window_count(seconds, expected):
    n = int(seconds * PPG_FS)
    assert count_windows(n, PPG_FS) == expected
    assert len(cut_windows(np.zeros(n), PPG_FS)) == expected


def test_window_edges_cover_the_same_seconds_at_both_rates():
    ppg_time = np.arange(20 * PPG_FS) / PPG_FS
    acc_time = np.repeat((np.arange(20 * ACC_FS) / ACC_FS)[:, None], 3, axis=1)
    ppg, acc = cut_windows(ppg_time, PPG_FS), cut_windows(acc_time, ACC_FS)
    assert ppg.shape == (7, 512)
    assert acc.shape == (7, 256, 3)
    np.testing.assert_array_equal(ppg[:, 0], np.arange(7) * 2)
    np.testing.assert_array_equal(acc[:, 0, 0], np.arange(7) * 2)
    assert ppg[0, -1] == 8 - 1 / PPG_FS


def test_synthetic_labels_match_window_count():
    rec = synthesize(duration_s=61, heart_rate_bpm=70)
    assert len(cut_windows(rec.ppg, PPG_FS)) == len(rec.window_hr_bpm)


def test_future_samples_do_not_change_past_windows():
    x = np.random.default_rng(0).normal(size=30 * PPG_FS)
    changed = x.copy()
    changed[20 * PPG_FS :] += 100
    # Windows 0-6 end at or before 20 s.
    np.testing.assert_array_equal(cut_windows(x, PPG_FS)[:7], cut_windows(changed, PPG_FS)[:7])


def test_majority_activity_and_mixed_flag():
    fs = 4
    activity = np.repeat([1, 7], [11 * fs, 9 * fs])  # changes at 11 s
    codes, mixed = window_activity(activity, fs)
    # Windows start at 0, 2, ..., 12 s. Those starting at 4-10 s span the change.
    np.testing.assert_array_equal(codes, [1, 1, 1, 1, 7, 7, 7])
    np.testing.assert_array_equal(mixed, [False, False, True, True, True, True, False])
