"""Cut recordings into 8 s windows that start every 2 s."""

import numpy as np

PPG_FS = 64
ACC_FS = 32
WINDOW_S = 8
STEP_S = 2

MIXED_BELOW = 1.0  # a window is "mixed" if less than all of it is one activity


def count_windows(n_samples: int, fs: int) -> int:
    """Number of complete windows; an incomplete window at the end is not counted."""
    return max(0, (n_samples - WINDOW_S * fs) // (STEP_S * fs) + 1)


def cut_windows(x: np.ndarray, fs: int) -> np.ndarray:
    """Return a read-only view of shape (windows, samples, ...) without copying.

    Window i always covers seconds [2i, 2i + 8), whatever the sampling rate, so PPG and
    acceleration windows with the same index cover the same time.
    """
    size, step = WINDOW_S * fs, STEP_S * fs
    if len(x) < size:
        return np.empty((0, size, *x.shape[1:]), dtype=x.dtype)
    view = np.lib.stride_tricks.sliding_window_view(x, size, axis=0)[::step]
    return np.moveaxis(view, -1, 1)


def window_activity(activity: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Return each window's majority activity code and whether it mixes activities."""
    windows = cut_windows(activity, fs)
    codes = np.unique(activity)
    share = np.stack([(windows == c).mean(axis=1) for c in codes], axis=1)
    return codes[share.argmax(axis=1)], share.max(axis=1) < MIXED_BELOW
