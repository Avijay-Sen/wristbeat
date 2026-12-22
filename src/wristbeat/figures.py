"""Figures for reviewing the data. Only tuning subjects are plotted (see CLAUDE.md)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wristbeat.data import ACTIVITY_FS, Recording
from wristbeat.windows import ACC_FS, PPG_FS, STEP_S, WINDOW_S, window_activity

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # colorblind-safe as a set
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
    """Amplitude from 30 to 240 bpm, scaled so the largest peak is 1."""
    x = (x - x.mean(axis=0)) * np.hanning(len(x)).reshape(-1, *[1] * (x.ndim - 1))
    n = 64 * fs
    bpm = np.fft.rfftfreq(n, 1 / fs) * 60
    amplitude = np.abs(np.fft.rfft(x, n, axis=0))
    if x.ndim == 2:
        amplitude = np.linalg.norm(amplitude, axis=1)  # combine axes, whatever the wrist angle
    band = (bpm >= 30) & (bpm <= 240)
    return bpm[band], amplitude[band] / amplitude[band].max()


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
            ax_hr.set_title(
                f"Reference heart rate, whole activity (dot: window above, {hr:.0f} bpm)"
            )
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


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(fig)
