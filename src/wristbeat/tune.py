"""Choose the classical parameters by grid search on the tuning subjects."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from wristbeat.classical import Params, pulse_score, read_scores, track
from wristbeat.data import TUNING_SUBJECTS, load
from wristbeat.evaluate import check_subjects_allowed
from wristbeat.windows import ACC_FS, PPG_FS, cut_windows

GRID = {
    "tilt": (1.0, 1.25, 1.5, 1.75),
    "suppression": (0.0, 1.0, 2.0, 3.0, 4.5),
    "harmonic": (0.5, 0.75, 1.0),
    "sharpness": (1.0, 1.5, 2.5),
    "drift_bpm": (1.5, 2.5, 4.0),
    # Not searched below 1e-5: lower scores slightly better here, but a tracker that can
    # hardly restart may stay lost on someone new.
    "restart": (1e-5, 1e-3),
}
SPECTRUM_KEYS = ("tilt", "suppression", "harmonic")
TRACK_KEYS = ("sharpness", "drift_bpm", "restart")


def _errors_for_spectrum(folder: Path, subjects: tuple, spectrum_values: tuple) -> list:
    """(params, tracking, MAE per subject) for all settings sharing one spectrum setting."""
    recordings = [load(folder, s) for s in subjects]
    longest = max(len(r.hr_bpm) for r in recordings)
    fixed = dict(zip(SPECTRUM_KEYS, spectrum_values, strict=True))
    scores = None
    for i, rec in enumerate(recordings):
        params = Params(**fixed, sharpness=1, drift_bpm=1, restart=0)
        windows = cut_windows(rec.ppg, PPG_FS), cut_windows(rec.acc, ACC_FS)
        bpm, score = pulse_score(*windows, params)
        if scores is None:
            scores = np.zeros((len(recordings), longest, len(bpm)), dtype=np.float32)
        scores[i, : len(score)] = score  # zeros after the end cannot affect earlier windows
    out = []
    runs = [(v, True) for v in product(*(GRID[k] for k in TRACK_KEYS))]
    # Without tracking, only the sharpness matters.
    runs += [((s, GRID["drift_bpm"][0], GRID["restart"][0]), False) for s in GRID["sharpness"]]
    for values, tracking in runs:
        params = Params(**fixed, **dict(zip(TRACK_KEYS, values, strict=True)))
        estimates, _ = (track if tracking else read_scores)(bpm, scores, params)
        mae = [
            np.abs(e[: len(r.hr_bpm)] - r.hr_bpm).mean()
            for e, r in zip(estimates, recordings, strict=True)
        ]
        out.append((params, tracking, mae))
    return out


def grid_search(folder: Path, subjects=TUNING_SUBJECTS, workers: int = 4) -> dict:
    """Best parameters by mean subject MAE, and an estimate of how well tuning generalizes."""
    check_subjects_allowed(subjects)
    settings = list(product(*(GRID[k] for k in SPECTRUM_KEYS)))
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(_errors_for_spectrum, folder, tuple(subjects), s) for s in settings]
        results = [r for job in jobs for r in job.result()]
    ablations = {
        name: _best(results, suppression, tracking)
        for name, suppression, tracking in (
            ("No motion suppression", False, True),
            ("No tracking", True, False),
            ("Neither", False, False),
        )
    }
    results = [r for r in results if r[1]]
    params = [p for p, _, _ in results]
    mae = np.array([m for _, _, m in results])  # (settings, subjects)

    best = int(mae.mean(axis=1).argmin())
    # Tune on four subjects and score the fifth, in turn. The best grid score itself is
    # optimistic, because it was picked for being the lowest.
    left_out = {}
    for i, subject in enumerate(subjects):
        chosen = int(np.delete(mae, i, axis=1).mean(axis=1).argmin())
        left_out[subject] = {"mae": float(mae[chosen, i]), "params": vars(params[chosen])}
    return {
        "settings_tried": len(params),
        "grid": {k: list(v) for k, v in GRID.items()},
        "best_params": vars(params[best]),
        "best_mae": float(mae[best].mean()),
        "ablations": ablations,
        "settings_within_0_5_bpm_of_best": int((mae.mean(axis=1) < mae[best].mean() + 0.5).sum()),
        "left_out": left_out,
        "left_out_mae": float(np.mean([v["mae"] for v in left_out.values()])),
    }


def _best(results: list, suppression: bool, tracking: bool) -> dict:
    """Best setting with a step left out, so an ablation is not judged on borrowed parameters."""
    allowed = [
        (float(np.mean(m)), p)
        for p, tracked, m in results
        if tracked == tracking and (suppression or p.suppression == 0)
    ]
    mae, params = min(allowed, key=lambda r: r[0])
    return {"mae": mae, "params": vars(params)}
