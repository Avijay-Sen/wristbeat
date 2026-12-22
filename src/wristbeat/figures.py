"""Figures for reviewing the data. Only tuning subjects are plotted (see CLAUDE.md)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from wristbeat.data import ACTIVITY_FS, Recording
from wristbeat.dsp import spectrum
from wristbeat.windows import ACC_FS, PPG_FS, STEP_S, WINDOW_S, window_activity

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # colorblind-safe as a set
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#338ced", "#0e3d7e"])
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "lines.linewidth": 1.5,
    "legend.frameon": False,
}


def _spectrum(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Spectrum of one window, scaled so the largest peak is 1."""
    bpm, amplitude = spectrum(x[None], fs)
    amplitude = amplitude[0]
    if amplitude.ndim == 2:
        amplitude = np.linalg.norm(amplitude, axis=1)  # combine axes, whatever the wrist angle
    return bpm, amplitude / amplitude.max()


def signals_figure(rec: Recording, subject: int, path: Path) -> None:
    """Sitting beside walking: PPG, acceleration, reference heart rate, and spectra.

    The 8 s window is the middle one of each activity, so it is not hand-picked.
    """
    codes, mixed = window_activity(rec.activity, ACTIVITY_FS)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(4, 2, figsize=(11, 11), sharey="row", layout="constrained")
        for col, (code, name) in enumerate({1: "Sitting", 7: "Walking"}.items()):
            windows = np.flatnonzero((codes == code) & ~mixed)
            middle = windows[len(windows) // 2]
            start, hr = middle * STEP_S, rec.hr_bpm[middle]
            ppg = rec.ppg[start * PPG_FS : (start + WINDOW_S) * PPG_FS]
            acc = rec.acc[start * ACC_FS : (start + WINDOW_S) * ACC_FS]
            ax_ppg, ax_acc, ax_hr, ax_spec = axes[:, col]

            ax_ppg.plot(np.arange(len(ppg)) / PPG_FS, ppg, color=BLUE)
            ax_ppg.set_title(f"{name}: wrist PPG, one 8 s window")
            for axis, color in enumerate((BLUE, ORANGE, AQUA)):
                ax_acc.plot(
                    np.arange(len(acc)) / ACC_FS, acc[:, axis], color=color, label="xyz"[axis]
                )
            ax_acc.set_title("Wrist acceleration, same window")
            ax_acc.set_xlabel("Seconds into window")

            minutes = (windows * STEP_S + WINDOW_S / 2) / 60
            ax_hr.plot(minutes, rec.hr_bpm[windows], color=BLUE)
            ax_hr.plot((start + WINDOW_S / 2) / 60, hr, "o", ms=8, color=INK, mec="white", mew=1)
            ax_hr.set_title(f"Reference heart rate (dot: window above, {hr:.0f} bpm)")
            ax_hr.set_xlabel("Minutes into recording")

            ax_spec.plot(*_spectrum(ppg, PPG_FS), color=BLUE, label="PPG")
            bpm, motion = _spectrum(acc, ACC_FS)
            # At rest the scaled motion spectrum is only sensor noise, so say how big it is.
            size_mg = 1000 * np.linalg.norm(acc.std(axis=0))
            ax_spec.plot(bpm, motion, color=ORANGE, label="Acceleration")
            ax_spec.axvline(hr, color=INK, lw=1, ls="--", label="Reference heart rate")
            ax_spec.set_title(f"Spectra, each scaled to its peak (motion {size_mg:.0f} mg RMS)")
            ax_spec.set_xlabel("Beats or steps per minute")
        axes[0, 0].set_ylabel("Device units")
        axes[1, 0].set_ylabel("g")
        axes[2, 0].set_ylabel("bpm")
        axes[3, 0].set_ylabel("Relative amplitude")
        axes[1, 0].legend(ncols=3, loc="upper right")
        axes[3, 0].legend(loc="upper right")
        fig.suptitle(f"PPG-DaLiA subject {subject}", x=0.01, ha="left", fontsize=13)
        _save(fig, path)


def lag_figure(lags_s: np.ndarray, curves: dict[int, np.ndarray], path: Path) -> None:
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, len(curves), figsize=(12, 3.2), sharey=True, sharex=True, layout="constrained"
        )
        for ax, (subject, curve) in zip(axes, curves.items(), strict=True):
            best = curve.argmin()
            ax.axvline(0, color=MUTED, lw=1, ls="--")
            ax.plot(lags_s, curve, color=BLUE)
            ax.plot(lags_s[best], curve[best], "o", ms=8, color=BLUE, mec="white", mew=1)
            ax.set_title(f"Subject {subject}: lowest at {lags_s[best]:+.1f} s")
        axes[0].set_ylim(0, 1.05 * max(c.max() for c in curves.values()))
        axes[0].set_ylabel("Median error, bpm")
        fig.supxlabel("PPG window start relative to its label, seconds", fontsize=10, color=MUTED)
        fig.suptitle(
            "Error while sitting is lowest when PPG is read slightly late", x=0.01, ha="left"
        )
        _save(fig, path)


def bland_altman_figure(scored: dict, methods: dict, path: Path) -> None:
    """Error against the ECG reference, as counts because there are thousands of windows."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, len(scored), figsize=(11, 5), sharex=True, sharey=True, layout="constrained"
        )
        for ax, (name, by_subject) in zip(axes, scored.items(), strict=True):
            reference = np.concatenate([s.reference for s in by_subject.values()])
            error = np.concatenate([s.error for s in by_subject.values()])
            cells = ax.hexbin(
                reference, error, gridsize=60, extent=(30, 200, -160, 200), mincnt=1,
                bins="log", vmin=1, vmax=1000, cmap=BLUES, linewidths=0,
            )  # fmt: skip
            stats = methods[name]["bland_altman"]
            for key, label in {
                "upper": "upper 95% limit",
                "bias": "bias",
                "lower": "lower 95% limit",
            }.items():
                ax.axhline(stats[key], color=INK, lw=1, ls="-" if key == "bias" else "--")
                ax.annotate(
                    f"{label} {stats[key]:+.1f}", (1, stats[key]), xytext=(-2, 3),
                    xycoords=("axes fraction", "data"), textcoords="offset points", ha="right",
                )  # fmt: skip
            ax.set_title(name)
            ax.set_xlabel("ECG reference heart rate, bpm")
        axes[0].set_ylabel("Estimate minus reference, bpm")
        fig.colorbar(cells, ax=axes, label="Windows per cell", shrink=0.8)
        _save(fig, path)


def activity_figure(methods: dict, path: Path) -> None:
    names = list(next(iter(methods.values()))["per_activity"])
    with plt.rc_context(STYLE | {"axes.grid.axis": "x"}):
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        height = 0.8 / len(methods) - 0.04
        for i, ((method, result), color) in enumerate(
            zip(methods.items(), (BLUE, ORANGE, AQUA), strict=False)
        ):
            y = np.arange(len(names)) + (i - (len(methods) - 1) / 2) * (height + 0.04)
            values = [result["per_activity"][a]["mae"] for a in names]
            ax.barh(y, values, height, color=color, label=method)
            for yi, v in zip(y, values, strict=True):
                ax.annotate(
                    f"{v:.1f}", (v, yi), xytext=(4, 0), textcoords="offset points", va="center"
                )
        ax.set_yticks(range(len(names)), [n.capitalize() for n in names])
        ax.invert_yaxis()
        ax.set_xlabel("Mean absolute error, bpm (average of subjects)")
        ax.set_title("Error by activity", pad=28)
        ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(-0.01, 1))
        _save(fig, path)


def coverage_figure(curve: list[dict], path: Path) -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        x, y = [100 * p["coverage"] for p in curve], [p["mae"] for p in curve]
        ax.plot(x, y, "o-", color=BLUE, ms=6)
        for i in (0, 2):
            ax.annotate(
                f"{y[i]:.1f}", (x[i], y[i]), xytext=(0, 9), textcoords="offset points", ha="center"
            )
        ax.set_ylim(0, 1.2 * max(y))
        ax.invert_xaxis()
        ax.set_xlabel("Most confident windows kept, %")
        ax.set_ylabel("Mean absolute error, bpm")
        ax.set_title("Error as low-confidence windows are rejected")
        _save(fig, path)


def hard_case_figure(sweep: dict, distance: dict, path: Path) -> None:
    """Error when motion is close to the pulse: synthetic on the left, real on the right."""
    colors = {"Classical": BLUE, "No motion suppression": ORANGE, "No tracking": AQUA}
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
        for method, color in colors.items():
            left.plot(sweep["separation_bpm"], sweep["mae"][method], color=color, label=method)
            y = [b["mae"][method] for b in distance["bins"]]
            right.plot(range(len(y)), y, "o-", color=color, label=method)
        left.set_title("Synthetic: motion as strong as the pulse")
        left.set_xlabel("Step rate minus heart rate, bpm")
        left.set_ylabel("Mean absolute error, bpm")
        right.set_title("Real data while walking")
        right.set_xticks(range(len(distance["bins"])), [b["label"] for b in distance["bins"]])
        right.set_xlabel("Distance from strongest motion peak to heart rate, bpm")
        for ax in (left, right):
            ax.set_ylim(bottom=0)
        right.legend(loc="upper left")
        _save(fig, path)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(fig)
