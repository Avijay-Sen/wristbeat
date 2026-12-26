"""Build the C core, run it on recordings, and compare it with the Python method."""

import subprocess
from pathlib import Path

import numpy as np

from wristbeat.classical import estimate
from wristbeat.data import SUBJECTS, TUNING_SUBJECTS, Recording
from wristbeat.windows import ACC_FS, PPG_FS, STEP_S, cut_windows

C_FOLDER = Path(__file__).parents[2] / "c"
AGREE_BPM = 1.0  # R6


def build(folder: Path | None = None) -> Path:
    """Compile everything. A custom folder must have no spaces in its path: Make splits on them."""
    targets = [f"BUILD={folder or 'build'}", "all", "no-malloc"]
    command = ["make", "-s", "-C", C_FOLDER, *targets]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"C build failed:\n{done.stdout}{done.stderr}")
    return folder or C_FOLDER / "build"


def run_c(folder: Path, rec: Recording, tracking: bool = True) -> tuple[np.ndarray, float]:
    """Stream a recording through C. Returns (bpm, confidence) rows and ms per window."""
    ppg_step, acc_step = STEP_S * PPG_FS, STEP_S * ACC_FS
    steps = min(len(rec.ppg) // ppg_step, len(rec.acc) // acc_step)
    ppg = rec.ppg[: steps * ppg_step].reshape(steps, -1)
    acc = rec.acc[: steps * acc_step].reshape(steps, -1)
    stream = np.concatenate([ppg, acc], axis=1).astype(np.float32).tobytes()
    command = [folder / "run_stream", str(int(tracking))]
    done = subprocess.run(command, input=stream, check=True, capture_output=True)
    return np.frombuffer(done.stdout, np.float32).reshape(-1, 2).T, float(done.stderr)


def run_python(rec: Recording, tracking: bool = True) -> np.ndarray:
    windows = cut_windows(rec.ppg, PPG_FS), cut_windows(rec.acc, ACC_FS)
    return np.stack(estimate(*windows, tracking=tracking))


def parity_report(folder: Path, recordings: dict[int, Recording]) -> dict:
    """R6: how closely C and Python agree, window by window."""
    report = {}
    for name, tracking in (("with_tracking", True), ("without_tracking", False)):
        differences, confidence, times, error = {}, [], [], {}
        for s, rec in recordings.items():
            ours, ms = run_c(folder, rec, tracking)
            theirs = run_python(rec, tracking)
            if ours.shape != theirs.shape:
                raise ValueError(
                    f"subject {s}: {ours.shape[1]} C and {theirs.shape[1]} Python rows"
                )
            differences[s] = np.abs(ours[0] - theirs[0])
            confidence.append(np.abs(ours[1] - theirs[1]))
            error[s] = np.abs(ours[0] - rec.hr_bpm).mean()
            times.append(ms)
        pooled = np.concatenate(list(differences.values()))
        report[name] = {
            "windows": len(pooled),
            "share_within_1_bpm": float((pooled <= AGREE_BPM).mean()),
            "windows_beyond_1_bpm": {s: int((d > AGREE_BPM).sum()) for s, d in differences.items()},
            "median_difference_bpm": float(np.median(pooled)),
            "max_difference_bpm": float(pooled.max()),
            "max_confidence_difference": float(np.concatenate(confidence).max()),
        }
        if tracking:
            held_out = [error[s] for s in SUBJECTS if s not in TUNING_SUBJECTS and s in error]
            if held_out:
                report[name]["c_mae_held_out_bpm"] = float(np.mean(held_out))
            report[name]["desktop_ms_per_window"] = float(np.median(times))
    return report


def memory(folder: Path) -> dict:
    """R7: RAM held between calls, stack use reported by the compiler, and allocator use."""
    state = int(subprocess.run([folder / "print_size"], check=True, capture_output=True).stdout)
    frames = {}
    for path in (folder / "core").glob("*.su"):
        for line in path.read_text().splitlines():
            where, size, _ = line.split("\t")
            # GCC adds suffixes such as ".constprop.0" to functions it specializes.
            name = where.split(":")[-1].split(".")[0]
            frames[name] = max(int(size), frames.get(name, 0))
    # hr_step > add_power (inlined or not) > kiss_fft > kf_work, which calls itself once per
    # factor: 512 = 4*4*4*4*2 and 256 = 4*4*4*4, so at most five deep.
    names = ("hr_step", "weigh_evidence", "add_power", "kiss_fft", "kiss_fft_stride")
    stack = sum(frames.get(n, 0) for n in names) + 5 * frames["kf_work"]
    return {
        "state_bytes": state,
        "stack_bytes_excluding_math_library": stack,
        "total_kb": (state + stack) / 1024,
        "limit_kb": 64,
        "dynamic_memory": False,  # build() fails if the core refers to an allocator
        "note": "Sizes from this computer's compiler. A microcontroller's will differ slightly.",
    }
