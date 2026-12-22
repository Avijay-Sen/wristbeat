"""Convert the PPG-DaLiA pickles once to small .npz files, then load those.

See docs/data.md for the file layout and what was found in it.
"""

import _codecs
import pickle
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
from scipy.signal import resample_poly

from wristbeat.windows import ACC_FS

ARCHIVE_SHA256 = "5772387956e34e2e2dc4c2ddbeb98cb70569d5112fa4c13ee98a17680b84a1f3"
SUBJECTS = tuple(range(1, 16))
TUNING_SUBJECTS = SUBJECTS[:5]  # the only ones to plot or score before the Phase 3 freeze
ECG_FS = 700
ACTIVITY_FS = 4
ACTIVITIES = {
    0: "transition",
    1: "sitting",
    2: "stairs",
    3: "table soccer",
    4: "cycling",
    5: "driving",
    6: "lunch",
    7: "walking",
    8: "working",
}


@dataclass(frozen=True)
class Recording:
    ppg: np.ndarray  # (n,), 64 Hz, device units
    acc: np.ndarray  # (m, 3), 32 Hz, g
    activity: np.ndarray  # (k,), 4 Hz, codes in ACTIVITIES
    hr_bpm: np.ndarray  # reference heart rate per 8 s window
    rpeaks: np.ndarray  # R-peak sample indices in the 700 Hz ECG
    n_ecg: int  # ECG length in samples
    chest_motion: np.ndarray  # chest acceleration magnitude at 32 Hz, only to check timing


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickling can run any code the file names, so allow only what arrays need."""

    _multiarray = ("numpy.core.multiarray", "numpy._core.multiarray")
    _allowed = {
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
        ("_codecs", "encode"): _codecs.encode,
        **{(m, "_reconstruct"): np._core.multiarray._reconstruct for m in _multiarray},
    }

    def find_class(self, module, name):
        try:
            return self._allowed[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"refused to load {module}.{name}") from None


def read_pickle(f: IO[bytes]) -> Recording:
    # The files were written by Python 2, whose byte strings need latin1.
    raw = _NumpyOnlyUnpickler(f, encoding="latin1").load()
    while f.read(1 << 20):  # reading to the end makes zipfile verify its checksum
        pass
    wrist, chest = raw["signal"]["wrist"], raw["signal"]["chest"]
    chest_g = np.linalg.norm(chest["ACC"], axis=1)
    return Recording(
        ppg=wrist["BVP"].ravel().astype(np.float32),
        acc=wrist["ACC"].astype(np.float32),
        activity=raw["activity"].ravel().astype(np.int8),
        hr_bpm=raw["label"].astype(np.float64),
        rpeaks=raw["rpeaks"].astype(np.int64),
        n_ecg=len(chest["ECG"]),
        chest_motion=resample_poly(chest_g, ACC_FS, ECG_FS).astype(np.float32),
    )


def _npz_path(folder: Path, subject: int) -> Path:
    return folder / f"S{subject}.npz"


def _convert_one(inner_zip: Path, folder: Path, subject: int) -> None:
    with zipfile.ZipFile(inner_zip) as z, z.open(f"PPG_FieldStudy/S{subject}/S{subject}.pkl") as f:
        rec = read_pickle(f)
    part = folder / f"S{subject}.part.npz"
    np.savez_compressed(part, **vars(rec))
    part.rename(_npz_path(folder, subject))


def convert(archive: Path, folder: Path, subjects=SUBJECTS, workers: int = 2) -> None:
    """Write one .npz per subject, skipping those already there.

    Each worker holds a pickle of up to 1.7 GB in memory, hence only two by default.
    """
    todo = [s for s in subjects if not _npz_path(folder, s).exists()]
    if not todo:
        return
    folder.mkdir(parents=True, exist_ok=True)
    inner = archive.with_name("data.zip")
    if not inner.exists():
        part = inner.with_name("data.zip.part")
        with zipfile.ZipFile(archive) as z, z.open("data.zip") as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        part.rename(inner)
    with ProcessPoolExecutor(workers) as pool:
        for job in [pool.submit(_convert_one, inner, folder, s) for s in todo]:
            job.result()


def load(folder: Path, subject: int) -> Recording:
    with np.load(_npz_path(folder, subject), allow_pickle=False) as z:
        return Recording(**{k: z[k] for k in z.files if k != "n_ecg"}, n_ecg=int(z["n_ecg"]))
