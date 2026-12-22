"""Two baselines any real method has to beat."""

import numpy as np

from wristbeat.dsp import spectrum
from wristbeat.windows import PPG_FS


def naive_peak(ppg_windows: np.ndarray) -> np.ndarray:
    """Heart rate as the largest PPG spectral peak. Ignores motion and earlier windows."""
    bpm, amplitude = spectrum(ppg_windows, PPG_FS)
    return bpm[amplitude.argmax(axis=1)]


def training_mean(references: dict[int, np.ndarray], predicted_subject: int) -> float:
    """Average heart rate of everyone except the subject being predicted."""
    return float(np.mean([hr.mean() for s, hr in references.items() if s != predicted_subject]))
