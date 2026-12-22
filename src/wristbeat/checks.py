"""Check that the converted data is complete and that labels line up with the signals."""

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from wristbeat.data import ACTIVITIES, ACTIVITY_FS, ECG_FS, Recording
from wristbeat.windows import (
    ACC_FS,
    PPG_FS,
    STEP_S,
    WINDOW_S,
    count_windows,
    window_activity,
)

SITTING = 1


def structure(rec: Recording) -> dict:
    """Lengths and counts, reported as found. Nothing is trimmed to make them agree."""
    counts = {
        "ppg": count_windows(len(rec.ppg), PPG_FS),
        "acc": count_windows(len(rec.acc), ACC_FS),
        "activity": count_windows(len(rec.activity), ACTIVITY_FS),
        "ecg": count_windows(rec.n_ecg, ECG_FS),
    }
    codes, mixed = window_activity(rec.activity, ACTIVITY_FS)
    return {
        "seconds": {
            "ppg": len(rec.ppg) / PPG_FS,
            "acc": len(rec.acc) / ACC_FS,
            "activity": len(rec.activity) / ACTIVITY_FS,
            "ecg": rec.n_ecg / ECG_FS,
        },
        "windows": counts,
        "labels": len(rec.hr_bpm),
        "counts_match": set(counts.values()) == {len(rec.hr_bpm)},
        "non_finite_values": int(
            sum((~np.isfinite(x)).sum() for x in (rec.ppg, rec.acc, rec.hr_bpm))
        ),
        "label_range_bpm": [float(rec.hr_bpm.min()), float(rec.hr_bpm.max())],
        "windows_per_activity": {
            name: int((codes == code).sum()) for code, name in ACTIVITIES.items()
        },
        "mixed_windows": int(mixed.sum()),
    }


def is_plausible(interval_s: np.ndarray) -> np.ndarray:
    return (interval_s >= 0.25) & (interval_s <= 2.5)


def heart_rate_from_rpeaks(rpeaks: np.ndarray, n_windows: int, fs: int = ECG_FS) -> np.ndarray:
    """Mean instantaneous heart rate per window, from intervals whose midpoint is inside it.

    Intervals that would mean more than 240 or less than 24 bpm are skipped: a few supplied
    R-peaks are duplicated or nearly so.
    """
    times = rpeaks / fs
    intervals = np.diff(times)
    ok = is_plausible(intervals)
    beat_times, rates = ((times[1:] + times[:-1]) / 2)[ok], 60 / intervals[ok]
    out = np.full(n_windows, np.nan)
    for i in range(n_windows):
        inside = (beat_times >= i * STEP_S) & (beat_times < i * STEP_S + WINDOW_S)
        if inside.any():
            out[i] = rates[inside].mean()
    return out


def label_agreement(rec: Recording) -> dict:
    """Compare the supplied labels with heart rate recomputed from the supplied R-peaks."""
    error = np.abs(heart_rate_from_rpeaks(rec.rpeaks, len(rec.hr_bpm)) - rec.hr_bpm)
    return {
        "mean_abs_diff_bpm": float(np.nanmean(error)),
        "p99_abs_diff_bpm": float(np.nanpercentile(error, 99)),
        "max_abs_diff_bpm": float(np.nanmax(error)),
        "windows_without_beats": int(np.isnan(error).sum()),
        "implausible_rpeak_intervals": int((~is_plausible(np.diff(rec.rpeaks) / ECG_FS)).sum()),
    }


def spectral_peak_bpm(windows: np.ndarray, fs: int) -> np.ndarray:
    """Largest spectral peak in 30-240 bpm. Good enough at rest, which is all we need here."""
    x = (windows - windows.mean(axis=1, keepdims=True)) * np.hanning(windows.shape[1])
    n = 64 * fs  # zero-pad to 64 s, for bins about 0.94 bpm apart
    bpm = np.fft.rfftfreq(n, 1 / fs) * 60
    band = (bpm >= 30) & (bpm <= 240)
    return bpm[band][np.abs(np.fft.rfft(x, n))[:, band].argmax(axis=1)]


def lag_curve(rec: Recording, lags_s: np.ndarray) -> np.ndarray:
    """Median error while sitting when the PPG window starts lag seconds after its label's.

    If signals and labels are aligned, error is lowest near zero lag.
    """
    codes, mixed = window_activity(rec.activity, ACTIVITY_FS)
    n = min(len(codes), len(rec.hr_bpm))
    sitting = np.flatnonzero((codes[:n] == SITTING) & ~mixed[:n])
    starts = sitting * STEP_S * PPG_FS
    size = WINDOW_S * PPG_FS
    # Use the same windows at every lag, so the points on the curve are comparable.
    margin = int(np.abs(lags_s).max() * PPG_FS)
    keep = (starts >= margin) & (starts + size + margin <= len(rec.ppg))
    sitting, starts = sitting[keep], starts[keep]
    curve = []
    for lag in lags_s:
        index = (starts + round(lag * PPG_FS))[:, None] + np.arange(size)
        estimate = spectral_peak_bpm(rec.ppg[index], PPG_FS)
        curve.append(np.median(np.abs(estimate - rec.hr_bpm[sitting])))
    return np.array(curve)


def _best_lag(reference: np.ndarray, x: np.ndarray, fs: int, max_lag_s: float = 6) -> float:
    """Lag in seconds with the highest correlation; positive means x is later."""
    n, m = min(len(reference), len(x)), int(max_lag_s * fs)
    reference, x = reference[:n] - reference[:n].mean(), x[:n] - x[:n].mean()
    scores = [reference[m : n - m] @ x[m + k : n - m + k] for k in range(-m, m + 1)]
    return (int(np.argmax(scores)) - m) / fs


def ppg_delay_from_beats(rec: Recording) -> float:
    """PPG delay behind the ECG while sitting, from matching beat-to-beat interval changes.

    Independent of the labels and of any spectrum. Whole-recording filtering is fine here
    because this checks the data and is not part of an estimator.
    """
    sitting = np.flatnonzero(rec.activity == SITTING) / ACTIVITY_FS
    start, end = sitting[0] + 5, sitting[-1] - 5
    band = butter(3, [0.5, 4], "band", fs=PPG_FS, output="sos")
    ppg = sosfiltfilt(band, rec.ppg)
    inside = ppg[int(start * PPG_FS) : int(end * PPG_FS)]
    # Pulse onsets are troughs, which are sharper than the peaks.
    onsets, _ = find_peaks(-ppg, distance=int(0.4 * PPG_FS), prominence=0.3 * inside.std())

    fs = 20
    t = np.arange(start, end, 1 / fs)
    # Drop drifts slower than 25 s. Breathing makes the heart speed up and slow down every
    # few seconds, and that irregular pattern is what pins down the timing.
    slow = butter(2, 0.04, "high", fs=fs, output="sos")

    def interval_changes(times):
        d = np.diff(times)
        ok = is_plausible(d)
        return sosfiltfilt(slow, np.interp(t, ((times[1:] + times[:-1]) / 2)[ok], d[ok]))

    return _best_lag(interval_changes(rec.rpeaks / ECG_FS), interval_changes(onsets / PPG_FS), fs)


def wrist_motion_delay(rec: Recording) -> float:
    """Delay of the wrist accelerometer behind the chest one, over the whole recording."""
    high = butter(2, 0.5, "high", fs=ACC_FS, output="sos")
    smooth = butter(2, 1, fs=ACC_FS, output="sos")

    def envelope(x):
        return sosfiltfilt(smooth, np.abs(sosfiltfilt(high, x)))

    wrist = np.linalg.norm(rec.acc, axis=1)
    return _best_lag(envelope(rec.chest_motion), envelope(wrist), ACC_FS)
