"""Short excerpts for the demo, and the figure shared by the app and the README animation."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from wristbeat.classical import FROZEN, estimate, suppress_motion
from wristbeat.data import ACTIVITIES, ACTIVITY_FS, Recording
from wristbeat.dsp import MAX_BPM
from wristbeat.figures import AQUA, BLUE, INK, ORANGE, STYLE
from wristbeat.windows import ACC_FS, PPG_FS, STEP_S, WINDOW_S, cut_windows, window_activity

EXCERPTS = Path(__file__).parents[2] / "app" / "excerpts.npz"
MAX_WINDOWS = 120  # about 4 minutes
HARD_CASE = "Walking, worst case"


@dataclass(frozen=True)
class Excerpt:
    subject: int
    ppg: np.ndarray
    acc: np.ndarray
    hr_bpm: np.ndarray


@dataclass(frozen=True)
class Analysis:
    """Everything the figure needs, for every window of an excerpt."""

    ppg: np.ndarray
    acc: np.ndarray
    bpm: np.ndarray
    before: np.ndarray
    motion: np.ndarray
    after: np.ndarray
    estimate: np.ndarray
    confidence: np.ndarray
    mae: float


def choose_excerpts(recordings: dict[int, Recording], per_activity: dict) -> dict[str, Excerpt]:
    """One excerpt per activity, chosen by rule so that none is hand-picked.

    The person is the one with the middle error for that activity (the better of the middle
    two if the count is even), and the excerpt is the middle of their longest stretch of it.
    The worst walking result is added so that the demo also shows the method failing.
    """
    chosen = {}
    for code, name in ACTIVITIES.items():
        if name not in per_activity or code == 0:  # 0 is the change between two activities
            continue
        errors = per_activity[name]["mae_per_subject"]
        ranked = sorted(errors, key=errors.get)
        chosen[name.capitalize()] = (code, int(ranked[(len(ranked) - 1) // 2]))
        if name == "walking":
            chosen[HARD_CASE] = (code, int(ranked[-1]))
    return {title: _cut(recordings[s], s, code) for title, (code, s) in chosen.items()}


def _cut(rec: Recording, subject: int, code: int) -> Excerpt:
    windows = np.flatnonzero(window_activity(rec.activity, ACTIVITY_FS)[0] == code)
    stretches = np.split(windows, np.flatnonzero(np.diff(windows) > 1) + 1)
    longest = max(stretches, key=len)
    count = min(MAX_WINDOWS, len(longest))
    first = longest[(len(longest) - count) // 2]
    start, stop = first * STEP_S, (first + count - 1) * STEP_S + WINDOW_S
    return Excerpt(
        subject,
        rec.ppg[start * PPG_FS : stop * PPG_FS].astype(np.float32),
        rec.acc[start * ACC_FS : stop * ACC_FS].astype(np.float32),
        rec.hr_bpm[first : first + count].astype(np.float32),
    )


def save_excerpts(cases: dict[str, Excerpt], path: Path) -> None:
    arrays = {f"{t}/{k}": v for t, case in cases.items() for k, v in vars(case).items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_excerpts(path: Path = EXCERPTS) -> dict[str, Excerpt]:
    with np.load(path, allow_pickle=False) as z:
        fields: dict[str, dict] = {}
        for key in z.files:
            title, field = key.split("/")
            fields.setdefault(title, {})[field] = z[key]
    return {t: Excerpt(**f | {"subject": int(f["subject"])}) for t, f in fields.items()}


def analyze(case: Excerpt) -> Analysis:
    """Run the frozen classical method. Tracking starts fresh at the start of the excerpt."""
    ppg, acc = cut_windows(case.ppg, PPG_FS), cut_windows(case.acc, ACC_FS)
    bpm, before, motion, after = suppress_motion(ppg, acc, FROZEN)
    shown = bpm <= MAX_BPM
    rate, confidence = estimate(ppg, acc)
    mae = float(np.abs(rate - case.hr_bpm).mean())
    spectra = before[:, shown], motion[:, shown], after[:, shown]
    return Analysis(ppg, acc, bpm[shown], *spectra, rate, confidence, mae)


def draw(fig, title: str, case: Excerpt, result: Analysis, window: int) -> None:
    """Draw one window. The top chart stops at that window, as a watch would see it."""
    fig.clear()
    axes = fig.subplot_mosaic(
        [["rate", "rate"], ["sure", "sure"], ["ppg", "acc"], ["before", "after"]],
        height_ratios=[3, 1, 2, 2.4],
    )
    seen = slice(0, window + 1)
    seconds = np.arange(len(case.hr_bpm)) * STEP_S + WINDOW_S
    reference, rate = case.hr_bpm[window], result.estimate[window]

    ax = axes["rate"]
    ax.plot(seconds, case.hr_bpm, color=INK, lw=1.2, ls="--", label="ECG reference")
    ax.plot(seconds[seen], result.estimate[seen], color=BLUE, lw=2, label="Estimate from wrist")
    ax.plot(seconds[window], rate, "o", ms=8, color=BLUE, mec="white", mew=1)
    values = np.concatenate([case.hr_bpm, result.estimate])
    ax.set_ylim(values.min() - 10, values.max() + 10)
    ax.set_ylabel("bpm")
    ax.set_title(f"{title}: estimate {rate:.0f}, ECG {reference:.0f} bpm")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, borderaxespad=0.1)

    ax = axes["sure"]
    ax.fill_between(seconds[seen], result.confidence[seen], color=BLUE, alpha=0.35, lw=0)
    ax.plot(seconds[seen], result.confidence[seen], color=BLUE)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Confidence")
    ax.set_xlabel("Seconds")
    for name in ("rate", "sure"):
        axes[name].set_xlim(seconds[0] - 2, seconds[-1] + 2)

    axes["ppg"].plot(np.arange(result.ppg.shape[1]) / PPG_FS, result.ppg[window], color=BLUE)
    axes["ppg"].set_title("Wrist PPG, latest 8 s")
    for axis, color in enumerate((BLUE, ORANGE, AQUA)):
        t = np.arange(result.acc.shape[1]) / ACC_FS
        axes["acc"].plot(t, result.acc[window, :, axis], color=color, label="xyz"[axis])
    axes["acc"].set_title("Wrist acceleration, g")
    axes["acc"].legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, borderaxespad=0.1)

    for name, signal in (("ppg", result.ppg), ("acc", result.acc)):
        axes[name].set_ylim(*np.percentile(signal, [0.1, 99.9]))  # same scale for every window

    before, after = axes["before"], axes["after"]
    before.plot(result.bpm, result.motion[window], color=ORANGE, label="Acceleration")
    before.plot(result.bpm, result.before[window], color=BLUE, label="PPG")
    before.set_title("Before suppression")
    after.plot(result.bpm, result.after[window], color=BLUE)
    after.set_title("PPG after suppression (dashed: ECG)")
    before.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, borderaxespad=0.1)
    for ax in (before, after):
        ax.axvline(reference, color=INK, lw=1, ls="--")
        ax.set_xlim(result.bpm[0], result.bpm[-1])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Beats or steps per minute")


def demo_figure(title: str, case: Excerpt, result: Analysis, window: int):
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(9, 8), layout="constrained")
        draw(fig, title, case, result, window)
    return fig


def save_animation(title: str, case: Excerpt, path: Path, every: int = 3) -> None:
    result = analyze(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(9, 8), layout="constrained")
        frames = range(0, len(case.hr_bpm), every)
        animation = FuncAnimation(fig, lambda i: draw(fig, title, case, result, i), frames)
        animation.save(path, writer=PillowWriter(fps=4), dpi=80)
    plt.close(fig)
