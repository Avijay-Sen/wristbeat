"""Classical heart rate estimator: motion-suppressed spectrum, then tracking over time.

docs/design.md explains the choices. Everything uses the current and earlier windows only.
"""

from dataclasses import dataclass

import numpy as np

from wristbeat.dsp import MAX_BPM, spectrum
from wristbeat.windows import ACC_FS, PPG_FS

TINY = 1e-9
SCORE_FLOOR = 0.05  # no heart rate is ever ruled out by a single window
MOTION_HALF_G = 0.05  # motion level at which suppression reaches half strength
NEAR_BPM = 5  # confidence is the probability that heart rate is this close to the estimate


@dataclass(frozen=True)
class Params:
    tilt: float  # boosts higher rates, countering slow drift that dominates raw PPG
    suppression: float  # how strongly frequencies present in the acceleration are reduced
    harmonic: float  # credit a rate gets for also having a peak at twice that rate
    sharpness: float  # how much one window's evidence counts against the history
    drift_bpm: float  # typical heart rate change from one window to the next (2 s)
    restart: float  # chance per window that history is wrong, so a lost track can recover


# Best grid setting on subjects 1-5 (results/parameter_search.json). Do not change these after
# subjects 6-15 have been scored.
FROZEN = Params(
    tilt=1.5, suppression=2.0, harmonic=0.75, sharpness=1.0, drift_bpm=2.5, restart=1e-5
)


def suppress_motion(
    ppg_windows: np.ndarray, acc_windows: np.ndarray, params: Params
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Spectra from 30 to 480 bpm: (bpm, PPG, acceleration, PPG after motion suppression)."""
    # Go up to twice the top rate, so that every candidate's second harmonic is available.
    # Selecting bins here is also the 0.5-4 Hz band-pass.
    bpm, ppg = spectrum(ppg_windows, PPG_FS, MAX_BPM * 2)
    _, acc = spectrum(acc_windows, ACC_FS, MAX_BPM * 2)
    acc = np.linalg.norm(acc, axis=2)  # combine axes, so wrist orientation does not matter
    ppg, acc = _tilt_and_scale(ppg, bpm, params.tilt), _tilt_and_scale(acc, bpm, params.tilt)

    # Divide rather than subtract: a pulse at the step rate is weakened, never erased.
    # When the wrist is still, the scaled acceleration is only noise, so ease off.
    motion_g = np.linalg.norm(acc_windows.std(axis=1), axis=1)
    strength = params.suppression * motion_g / (motion_g + MOTION_HALF_G)
    return bpm, ppg, acc, ppg / (1 + strength[:, None] * acc)


def pulse_score(
    ppg_windows: np.ndarray, acc_windows: np.ndarray, params: Params
) -> tuple[np.ndarray, np.ndarray]:
    """How pulse-like each candidate rate looks in each window. Returns (bpm, score)."""
    bpm, _, _, clean = suppress_motion(ppg_windows, acc_windows, params)

    # Bins start at 30 bpm and are evenly spaced, so twice bin i's rate is at 2i + offset.
    n = (bpm <= MAX_BPM).sum()
    offset = round(bpm[0] / (bpm[1] - bpm[0]))
    score = clean[:, :n] + params.harmonic * clean[:, 2 * np.arange(n) + offset]
    return bpm[:n], score / (score.max(axis=1, keepdims=True) + TINY)


def _tilt_and_scale(amplitude: np.ndarray, bpm: np.ndarray, tilt: float) -> np.ndarray:
    tilted = amplitude * (bpm / 60) ** tilt
    peak = tilted[:, bpm <= MAX_BPM].max(axis=1, keepdims=True)
    return tilted / (peak + TINY)


def track(bpm: np.ndarray, score: np.ndarray, params: Params) -> tuple[np.ndarray, np.ndarray]:
    """Follow heart rate through score, shaped (..., windows, rates).

    This keeps a probability for every candidate rate. Each step spreads it out, because
    heart rate may have changed, then multiplies by the new window's score (a Bayes filter).
    Implausible jumps lose because little probability spreads that far in 2 s.
    """
    move = np.exp(-0.5 * ((bpm[:, None] - bpm) / params.drift_bpm) ** 2)
    move /= move.sum(axis=1, keepdims=True)
    evidence = (score + SCORE_FLOOR) ** params.sharpness
    belief = np.full((*score.shape[:-2], len(bpm)), 1 / len(bpm))
    estimates, confidences = np.empty(score.shape[:-1]), np.empty(score.shape[:-1])
    for i in range(score.shape[-2]):
        belief = (1 - params.restart) * (belief @ move) + params.restart / len(bpm)
        belief = belief * evidence[..., i, :]
        belief /= belief.sum(axis=-1, keepdims=True)
        estimates[..., i], confidences[..., i] = _read_out(bpm, belief)
    return estimates, confidences


def _read_out(bpm: np.ndarray, belief: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average rate around the most likely one (finer than the grid), and its probability."""
    peak = bpm[belief.argmax(axis=-1)]
    near = belief * (np.abs(bpm - peak[..., None]) <= NEAR_BPM)
    mass = near.sum(axis=-1)
    return (near * bpm).sum(axis=-1) / mass, np.minimum(mass, 1)


def read_scores(
    bpm: np.ndarray, score: np.ndarray, params: Params
) -> tuple[np.ndarray, np.ndarray]:
    """Judge each window alone, without tracking. Used to measure what tracking adds."""
    evidence = (score + SCORE_FLOOR) ** params.sharpness
    return _read_out(bpm, evidence / evidence.sum(axis=-1, keepdims=True))


def estimate(
    ppg_windows: np.ndarray,
    acc_windows: np.ndarray,
    params: Params = FROZEN,
    tracking: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Heart rate in bpm and confidence from 0 to 1, for consecutive windows."""
    bpm, score = pulse_score(ppg_windows, acc_windows, params)
    return (track if tracking else read_scores)(bpm, score, params)
