"""Synthetic wrist recordings with a known heart rate.

These signals check that the code does what we intend. They are far simpler than real
PPG, so good results on them say nothing about accuracy on people.
"""

from dataclasses import dataclass

import numpy as np

from wristbeat.windows import ACC_FS, PPG_FS, STEP_S, WINDOW_S

# Relative harmonic amplitudes. A pulse is not a sine wave, so its spectrum has peaks at
# multiples of the heart rate, which a tracker can mistake for the heart rate itself.
PULSE_HARMONICS = (1.0, 0.5, 0.2)
# Motion as a multiple of step rate. The arm swings once per two steps, hence 0.5.
MOTION_COMPONENTS = {0.5: 0.4, 1.0: 1.0, 2.0: 0.4}
ACC_NOISE_G = 0.01


@dataclass(frozen=True)
class SyntheticRecording:
    ppg: np.ndarray  # (n,), arbitrary units, 64 Hz
    acc: np.ndarray  # (m, 3), in g, 32 Hz
    window_hr_bpm: np.ndarray  # true mean heart rate in each 8 s window, every 2 s


def synthesize(
    duration_s: int,
    heart_rate_bpm: float | tuple[float, float],
    step_rate_bpm: float | None = None,
    motion: float = 0.0,
    noise: float = 0.0,
    seed: int = 0,
) -> SyntheticRecording:
    """Generate PPG and acceleration.

    heart_rate_bpm: a constant, or (start, end) for a linear ramp.
    motion: amplitude of the step-rate artifact in the PPG; the pulse fundamental is 1.
    noise: standard deviation of white noise added to the PPG.
    """
    if motion and step_rate_bpm is None:
        raise ValueError("motion needs a step_rate_bpm")
    if duration_s < WINDOW_S:
        raise ValueError(f"duration_s must be at least {WINDOW_S}")

    rng = np.random.default_rng(seed)
    start, end = np.broadcast_to(heart_rate_bpm, 2).astype(float)
    slope = (end - start) / duration_s
    t = np.arange(duration_s * PPG_FS) / PPG_FS
    t_acc = np.arange(duration_s * ACC_FS) / ACC_FS

    # Phase is the integral of frequency. Using rate * t directly would make a ramp
    # change twice as fast as intended.
    beats = (start * t + slope * t**2 / 2) / 60 + rng.random()
    ppg = sum(a * np.cos(2 * np.pi * k * beats) for k, a in enumerate(PULSE_HARMONICS, 1))

    acc = np.zeros((len(t_acc), 3))
    acc[:, 2] = 1.0  # gravity
    phases = rng.random(len(MOTION_COMPONENTS))
    if motion:
        for (multiple, amplitude), phase in zip(MOTION_COMPONENTS.items(), phases, strict=True):
            freq_hz = multiple * step_rate_bpm / 60
            # Fixed phase offset: PPG artifacts are related to, not copies of, acceleration.
            ppg += motion * amplitude * np.cos(2 * np.pi * (freq_hz * t + phase) + 0.8)
            axis = 0 if multiple < 1 else 2  # arm swing is horizontal, impacts are vertical
            acc[:, axis] += 0.2 * motion * amplitude * np.cos(2 * np.pi * (freq_hz * t_acc + phase))
    acc += rng.normal(0, ACC_NOISE_G, acc.shape)
    ppg = ppg + noise * rng.standard_normal(len(t))

    # The mean of a linear ramp over a window is its value at the window's center.
    window_starts = np.arange(0, duration_s - WINDOW_S + 1, STEP_S)
    window_hr = start + slope * (window_starts + WINDOW_S / 2)
    return SyntheticRecording(ppg, acc, window_hr)
