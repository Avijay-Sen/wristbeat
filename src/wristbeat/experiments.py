"""Run each method on each subject, and probe the known hard case."""

from collections.abc import Callable
from functools import partial

import numpy as np

from wristbeat.baselines import naive_peak, training_mean
from wristbeat.classical import Params, estimate
from wristbeat.data import ACTIVITIES, ACTIVITY_FS, Recording
from wristbeat.dsp import spectrum
from wristbeat.evaluate import Scored
from wristbeat.synth import synthesize
from wristbeat.windows import ACC_FS, PPG_FS, cut_windows, window_activity

WALKING = next(code for code, name in ACTIVITIES.items() if name == "walking")
# Each ablation uses its own best parameters from results/parameter_search.json. Keeping the
# full method's parameters would make the missing step look far more important than it is.
_WITHOUT = partial(Params, sharpness=1.0, restart=1e-5)
ABLATIONS = {
    "Classical": {},
    "No motion suppression": {
        "params": _WITHOUT(tilt=1.0, suppression=0.0, harmonic=0.5, drift_bpm=2.5)
    },
    "No tracking": {
        "params": _WITHOUT(tilt=1.25, suppression=1.0, harmonic=1.0, drift_bpm=1.5),
        "tracking": False,
    },
    "Neither": {
        "params": _WITHOUT(tilt=1.0, suppression=0.0, harmonic=0.75, drift_bpm=1.5),
        "tracking": False,
    },
}


def classical_estimates(ppg_windows, acc_windows, **options):
    return estimate(ppg_windows, acc_windows, **options)


def naive_estimates(ppg_windows, acc_windows):
    return naive_peak(ppg_windows), None


def score_all(recordings: dict[int, Recording], method: Callable) -> dict[int, Scored]:
    out = {}
    for subject, rec in recordings.items():
        bpm, confidence = method(cut_windows(rec.ppg, PPG_FS), cut_windows(rec.acc, ACC_FS))
        activity, _ = window_activity(rec.activity, ACTIVITY_FS)
        out[subject] = Scored(bpm, rec.hr_bpm, activity, confidence)
    return out


def score_training_mean(
    recordings: dict[int, Recording], training: dict[int, np.ndarray] | None = None
) -> dict[int, Scored]:
    """Predict the average of the training subjects.

    Without separate training subjects, each subject is predicted from the others.
    """
    references = training or {s: rec.hr_bpm for s, rec in recordings.items()}
    out = {}
    for subject, rec in recordings.items():
        activity, _ = window_activity(rec.activity, ACTIVITY_FS)
        guess = np.full(len(rec.hr_bpm), training_mean(references, subject))
        out[subject] = Scored(guess, rec.hr_bpm, activity)
    return out


def synthetic_sweep(heart_rate: float = 90, seeds: int = 10) -> dict:
    """Error as the step rate moves through the heart rate, with equally strong motion."""
    separations = list(range(-50, 51, 5))
    mae = {method: [] for method in ABLATIONS}
    for separation in separations:
        errors = {method: [] for method in ABLATIONS}
        for seed in range(seeds):
            rec = synthesize(
                60, heart_rate, heart_rate + separation, motion=1, noise=0.5, seed=seed
            )
            windows = cut_windows(rec.ppg, PPG_FS), cut_windows(rec.acc, ACC_FS)
            for method, options in ABLATIONS.items():
                bpm, _ = estimate(*windows, **options)
                errors[method].append(np.abs(bpm - rec.window_hr_bpm).mean())
        for method in ABLATIONS:
            mae[method].append(float(np.mean(errors[method])))
    return {"heart_rate_bpm": heart_rate, "separation_bpm": separations, "mae": mae}


def error_by_motion_distance(
    recordings: dict[int, Recording], scored: dict[str, dict[int, Scored]]
) -> dict:
    """Error while walking, grouped by how close the strongest motion peak is to the pulse."""
    edges = [0, 5, 10, 15, 30, 60, np.inf]
    distances = {}
    for subject, rec in recordings.items():
        bpm, acc = spectrum(cut_windows(rec.acc, ACC_FS), ACC_FS)
        motion_peak = bpm[np.linalg.norm(acc, axis=2).argmax(axis=1)]
        distances[subject] = np.abs(motion_peak - rec.hr_bpm)
    bins = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        label = f"{low:.0f}-{high:.0f}" if np.isfinite(high) else f"{low:.0f}+"
        masks = {
            s: (d >= low) & (d < high) & (scored["Classical"][s].activity == WALKING)
            for s, d in distances.items()
        }
        mae = {
            method: float(
                np.concatenate([np.abs(x.error[masks[s]]) for s, x in by_subject.items()]).mean()
            )
            for method, by_subject in scored.items()
        }
        bins.append(
            {"label": label, "windows": int(sum(m.sum() for m in masks.values())), "mae": mae}
        )
    return {"activity": "walking", "averaging": "all windows pooled", "bins": bins}
