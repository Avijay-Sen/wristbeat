"""Compare the network with the classical method on the same held-out subjects."""

import time

import torch

from wristbeat.classical import FROZEN, pulse_score, read_scores, track
from wristbeat.cnn import (
    HELD_OUT,
    LEAVE_ONE_OUT,
    SEEDS,
    TRAINED_ON_FIVE,
    WITHIN_TUNING,
    WITHIN_TUNING_NO_SPEED,
)
from wristbeat.data import ACTIVITY_FS, SUBJECTS, TUNING_SUBJECTS, Recording
from wristbeat.evaluate import (
    Scored,
    advantage,
    confidence_check,
    coverage_curve,
    summarize,
)
from wristbeat.experiments import classical_estimates, score_all, score_training_mean
from wristbeat.model import BPM, PulseNet, network_inputs, predict
from wristbeat.windows import ACC_FS, PPG_FS, cut_windows, window_activity

CLASSICAL = "Classical (5 people)"
COLUMNS = {
    "CNN alone (5 people)": (TRAINED_ON_FIVE, "alone"),
    "CNN + tracking (5 people)": (TRAINED_ON_FIVE, "tracked"),
    "CNN alone (14 people)": (LEAVE_ONE_OUT, "alone"),
    "CNN + tracking (14 people)": (LEAVE_ONE_OUT, "tracked"),
}


def scored_run(estimates, recordings, run: str, seed: int, kind: str, subjects) -> dict:
    out = {}
    for s in subjects:
        bpm, confidence = estimates[f"{run}/{seed}/{s}/{kind}"].astype(float)
        activity, _ = window_activity(recordings[s].activity, ACTIVITY_FS)
        out[s] = Scored(bpm, recordings[s].hr_bpm, activity, confidence)
    return out


def compare(estimates, recordings: dict[int, Recording]) -> dict:
    """Every number for the report. Seed 0 is the headline; other seeds show the spread."""
    held_out = {s: recordings[s] for s in HELD_OUT}
    scored = {CLASSICAL: score_all(held_out, classical_estimates)}
    seeds = {}
    for column, (run, kind) in COLUMNS.items():
        by_seed = [scored_run(estimates, recordings, run, i, kind, HELD_OUT) for i in SEEDS]
        scored[column] = by_seed[0]
        seeds[column] = [summarize(s)["mae"] for s in by_seed]
    methods = {name: summarize(s) for name, s in scored.items()}
    training = {s: recordings[s].hr_bpm for s in TUNING_SUBJECTS}
    guess = summarize(score_training_mean(held_out, training))

    def mae(run, kind, subjects):
        return summarize(scored_run(estimates, recordings, run, 0, kind, subjects))["mae"]

    return {
        "methods": methods,
        "mae_by_seed": seeds,
        "advantage_over_classical": {
            column: advantage(methods[column], methods[CLASSICAL]) for column in COLUMNS
        },
        "advantage_over_guessing": {name: advantage(m, guess) for name, m in methods.items()},
        "confidence_check": {name: confidence_check(s) for name, s in scored.items()},
        "coverage": {name: coverage_curve(s) for name, s in scored.items()},
        "all_15_leave_one_out_mae": {
            kind: mae(LEAVE_ONE_OUT, kind, SUBJECTS) for kind in ("alone", "tracked")
        },
        "within_subjects_1_to_5_mae": {
            run: {kind: mae(run, kind, TUNING_SUBJECTS) for kind in ("alone", "tracked")}
            for run in (WITHIN_TUNING, WITHIN_TUNING_NO_SPEED)
        },
    }


def comparison_tables(report: dict) -> str:
    text = "\n## Difference from the classical method (bpm, positive means the CNN is better)\n\n"
    text += "| Network | Where | Mean | 95% interval | Subjects better |\n|---|---|---|---|---|\n"
    text += _advantage_rows(report["advantage_over_classical"])
    text += "\n## Difference from guessing the average of subjects 1-5 (bpm)\n\n"
    text += "| Method | Where | Mean | 95% interval | Subjects better |\n|---|---|---|---|---|\n"
    text += _advantage_rows(report["advantage_over_guessing"])
    text += "\n## Overall error with different random seeds (bpm)\n\n"
    text += "| Network | Seed 0 (reported above) | Seed 1 | Seed 2 |\n|---|---|---|---|\n"
    for column, values in report["mae_by_seed"].items():
        text += f"| {column} | {' | '.join(f'{v:.1f}' for v in values)} |\n"
    text += "\n## Error when only the most confident windows are kept (bpm)\n\n"
    names = list(report["coverage"])
    text += f"| Windows kept | {' | '.join(names)} |\n|---|{'---|' * len(names)}\n"
    for i, percent in enumerate(range(100, 0, -10)):
        row = " | ".join(f"{report['coverage'][n][i]['mae']:.1f}" for n in names)
        text += f"| {percent}% | {row} |\n"
    text += "\n## Is the confidence honest?\n\n"
    text += "Confidence claims to be the chance of being within 5 bpm of the ECG.\n\n"
    text += "| Method | Stated confidence | Windows | Average stated | Actually within 5 bpm |\n"
    text += "|---|---|---|---|---|\n"
    for name, groups in report["confidence_check"].items():
        for g in groups:
            span = f"{g['from']:.0%} to {g['to']:.0%}"
            label = "All" if (g["from"], g["to"]) == (0, 1) else span
            text += (
                f"| {name} | {label} | {g['windows']} | {g['stated']:.0%} | {g['actual']:.0%} |\n"
            )
    return text


def _advantage_rows(advantages: dict) -> str:
    text = ""
    for name, places in advantages.items():
        for place, r in places.items():
            low, high = r["ci95"]
            text += (
                f"| {name} | {place.capitalize()} | {r['mean_bpm']:+.1f} "
                f"| {low:+.1f} to {high:+.1f} | {r['subjects_better']} of {r['subjects']} |\n"
            )
    return text


def count_multiplications(net: PulseNet) -> int:
    total, hooks = [], []

    def hook(layer, _, output):
        if isinstance(layer, torch.nn.Conv1d):
            total.append(layer.in_channels * layer.kernel_size[0] * output[0].numel())
        else:
            total.append(layer.in_features * layer.out_features)

    for layer in net.modules():
        if isinstance(layer, torch.nn.Conv1d | torch.nn.Linear):
            hooks.append(layer.register_forward_hook(hook))
    net(torch.zeros(1, 4, 256))
    for h in hooks:
        h.remove()
    return sum(total)


def measure_speed(rec: Recording, windows: int = 1000, repeats: int = 5) -> dict:
    """Time per window, one window at a time on one CPU thread, as a watch would run."""
    torch.set_num_threads(1)
    net = PulseNet().eval()
    ppg = cut_windows(rec.ppg, PPG_FS)[:windows]
    acc = cut_windows(rec.acc, ACC_FS)[:windows]
    inputs = network_inputs(rec)[:windows]
    _, scores = pulse_score(ppg, acc, FROZEN)

    def classical():
        for i in range(windows):
            read_scores(*pulse_score(ppg[i : i + 1], acc[i : i + 1], FROZEN), FROZEN)

    def network():
        for i in range(windows):
            predict(net, inputs[i : i + 1])

    def best_ms(run):
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            run()
            times.append(time.perf_counter() - start)
        return 1000 * min(times) / windows

    parameters = sum(p.numel() for p in net.parameters())
    return {
        "classical_spectrum_ms": best_ms(classical),
        "cnn_ms": best_ms(network),
        "tracking_step_ms": best_ms(lambda: track(BPM, scores, FROZEN)),
        "cnn_parameters": parameters,
        "cnn_parameter_kb_float32": parameters * 4 / 1024,
        "cnn_multiplications": count_multiplications(net),
        "classical_tuned_parameters": len(vars(FROZEN)),
        "note": "Desktop CPU, Python code, one thread. Not a measurement on a watch.",
    }
