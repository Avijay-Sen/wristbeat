"""Spectral processing shared by the baselines, checks and figures."""

import numpy as np

MIN_BPM, MAX_BPM = 30, 240
PAD_S = 64  # zero-pad every window to 64 s: bins 0.94 bpm apart at any sampling rate


def spectrum(
    windows: np.ndarray, fs: int, max_bpm: float = MAX_BPM
) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude spectrum from 30 bpm to max_bpm along axis 1. Returns (bpm, amplitude).

    Padding places a peak more precisely. It does not separate peaks closer than about
    30 bpm, the width of the Hann window's main lobe for 8 s of signal.
    """
    taper = np.hanning(windows.shape[1]).reshape(1, -1, *[1] * (windows.ndim - 2))
    x = (windows - windows.mean(axis=1, keepdims=True)) * taper
    bpm = np.fft.rfftfreq(PAD_S * fs, 1 / fs) * 60
    band = (bpm >= MIN_BPM) & (bpm <= max_bpm)
    return bpm[band], np.abs(np.fft.rfft(x, PAD_S * fs, axis=1))[:, band]
