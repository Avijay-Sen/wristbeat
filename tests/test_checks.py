from dataclasses import replace

import numpy as np
import pytest

from wristbeat.checks import (
    heart_rate_from_rpeaks,
    label_agreement,
    lag_curve,
    ppg_delay_from_beats,
    structure,
    wrist_motion_delay,
)
from wristbeat.data import ACTIVITY_FS, ECG_FS, Recording
from wristbeat.windows import ACC_FS, PPG_FS

SECONDS = 300


def recording(ppg_delay_s=0.0, drop_labels=0, wrist_delay_s=0):
    """Sitting subject whose heart rate swings between 60 and 80 bpm once a minute,
    plus faster irregular changes."""

    def beats(t):
        slow = 10 * 60 / (2 * np.pi) * np.cos(2 * np.pi * t / 60)
        breathing = 5 * 4 / (2 * np.pi) * np.cos(2 * np.pi * t / 4 + 3 * np.sin(t / 7))
        return (70 * t - slow - breathing) / 60

    fine = np.arange(SECONDS * ECG_FS) / ECG_FS
    rpeaks = np.flatnonzero(np.diff(np.floor(beats(fine)))) + 1
    t = np.arange(SECONDS * PPG_FS) / PPG_FS - ppg_delay_s
    n = (SECONDS - 8) // 2 + 1
    bursts = np.random.default_rng(0).normal(size=SECONDS * ACC_FS)
    bursts *= np.repeat(np.random.default_rng(1).random(SECONDS) > 0.7, ACC_FS)
    return Recording(
        ppg=np.cos(2 * np.pi * beats(t)),
        acc=np.roll(bursts, wrist_delay_s * ACC_FS)[:, None] + [[5.0, 0, 0]],
        activity=np.ones(SECONDS * ACTIVITY_FS, dtype=np.int8),
        hr_bpm=heart_rate_from_rpeaks(rpeaks, n)[: n - drop_labels],
        rpeaks=rpeaks,
        n_ecg=SECONDS * ECG_FS,
        chest_motion=5 + bursts,
    )


def test_heart_rate_from_regular_beats():
    rpeaks = np.arange(0, 60 * ECG_FS, ECG_FS // 2)  # two beats per second
    np.testing.assert_allclose(heart_rate_from_rpeaks(rpeaks, 27), 120)


def test_structure_reports_missing_labels():
    assert structure(recording())["counts_match"]
    short = structure(recording(drop_labels=1))
    assert not short["counts_match"]
    assert short["labels"] == short["windows"]["ppg"] - 1


def test_label_agreement_is_exact_for_consistent_labels():
    assert label_agreement(recording())["max_abs_diff_bpm"] == 0


@pytest.mark.parametrize("delay", [0, 5, -5])
def test_lag_curve_finds_a_known_misalignment(delay):
    lags = np.arange(-10, 11)
    curve = lag_curve(recording(ppg_delay_s=delay), lags)
    assert lags[curve.argmin()] == pytest.approx(delay, abs=1)


def test_duplicate_rpeaks_are_skipped_and_counted():
    rec = recording()
    doubled = replace(rec, rpeaks=np.sort(np.append(rec.rpeaks, rec.rpeaks[50])))
    result = label_agreement(doubled)
    assert result["implausible_rpeak_intervals"] == 1
    assert result["max_abs_diff_bpm"] == 0


@pytest.mark.parametrize("delay", [0, 1.5])
def test_beat_timing_finds_a_known_ppg_delay(delay):
    assert ppg_delay_from_beats(recording(ppg_delay_s=delay)) == pytest.approx(delay, abs=0.5)


@pytest.mark.parametrize("delay", [0, 2])
def test_wrist_motion_delay_finds_a_known_delay(delay):
    assert wrist_motion_delay(recording(wrist_delay_s=delay)) == pytest.approx(delay, abs=0.1)
