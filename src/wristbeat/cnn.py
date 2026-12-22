"""Train the network in each comparison and save its estimates for every test subject."""

import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from wristbeat.classical import FROZEN, read_scores, track
from wristbeat.data import SUBJECTS, TUNING_SUBJECTS, load
from wristbeat.model import (
    BPM,
    SETTINGS,
    best_device,
    leave_one_out_splits,
    network_inputs,
    predict,
    train,
)

HELD_OUT = SUBJECTS[len(TUNING_SUBJECTS) :]
SEEDS = (0, 1, 2)
# Each run is a training recipe; the report explains what it is compared with.
WITHIN_TUNING = "tuning_leave_one_out"
WITHIN_TUNING_NO_SPEED = "tuning_leave_one_out_no_speed_change"
TRAINED_ON_FIVE = "trained_on_1_to_5"
LEAVE_ONE_OUT = "leave_one_out"


def plan_runs() -> list[tuple[str, int, tuple[int, ...], tuple[int, ...]]]:
    """(run, seed, test subjects, training subjects), quickest first."""
    runs = []
    for name in (WITHIN_TUNING, WITHIN_TUNING_NO_SPEED):
        runs += [(name, 0, (test,), tr) for test, tr in leave_one_out_splits(TUNING_SUBJECTS)]
    runs += [(TRAINED_ON_FIVE, seed, HELD_OUT, TUNING_SUBJECTS) for seed in SEEDS]
    for seed in SEEDS:
        for test, training in leave_one_out_splits(SUBJECTS):
            if seed == 0 or test in HELD_OUT:  # extra seeds only where results are compared
                runs.append((LEAVE_ONE_OUT, seed, (test,), training))
    return runs


def train_all(folder: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Returns estimates keyed "run/seed/subject/kind", and a record of how they were made."""
    recordings = {s: load(folder, s) for s in SUBJECTS}
    out, started = {}, time.perf_counter()
    runs = plan_runs()
    for i, (name, seed, tests, training) in enumerate(runs, 1):
        if set(tests) & set(training):
            raise RuntimeError(f"{name}: test subjects {tests} are also in training")
        settings = replace(SETTINGS, speed_share=0) if name == WITHIN_TUNING_NO_SPEED else SETTINGS
        net = train({s: recordings[s] for s in training}, settings, seed)
        for test in tests:
            probability = predict(net, network_inputs(recordings[test])).astype(float)
            score = probability / probability.max(axis=1, keepdims=True)
            # The same tracking, with the same frozen parameters, as the classical method.
            for kind, follow in (("alone", read_scores), ("tracked", track)):
                bpm, confidence = follow(BPM, score, FROZEN)
                key = f"{name}/{seed}/{test}/{kind}"
                out[key] = np.stack([bpm, confidence]).astype(np.float32)
        minutes = (time.perf_counter() - started) / 60
        print(f"{i}/{len(runs)} {name} seed {seed} test {tests} ({minutes:.1f} min)", flush=True)
    record = {"settings": asdict(SETTINGS), "device": best_device(), "seeds": list(SEEDS)}
    return out, record
