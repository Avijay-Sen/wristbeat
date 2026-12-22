"""Command line: wristbeat data | check-data"""

import argparse
import json
from pathlib import Path

import numpy as np

from wristbeat import checks
from wristbeat.data import ARCHIVE_SHA256, SUBJECTS, TUNING_SUBJECTS, convert, load
from wristbeat.download import URL, download

ARCHIVE = Path("data/raw/ppg_dalia.zip")
NPZ = Path("data/npz")
RESULTS = Path("results")
PLOT_SUBJECT = 3
LAGS_S = np.arange(-20, 20.5, 0.5)


def data() -> None:
    download(ARCHIVE, URL, ARCHIVE_SHA256)
    convert(ARCHIVE, NPZ)
    print(f"Data ready in {NPZ}")


def check_data() -> None:
    from wristbeat.figures import lag_figure, signals_figure

    subjects, curves = {}, {}
    for s in SUBJECTS:
        rec = load(NPZ, s)
        subjects[s] = {
            **checks.structure(rec),
            "labels_vs_rpeaks": checks.label_agreement(rec),
        }
        if s in TUNING_SUBJECTS:  # these checks look at PPG, so held-out subjects are excluded
            curves[s] = checks.lag_curve(rec, LAGS_S)
            subjects[s]["timing"] = {
                "lowest_error_lag_s": float(LAGS_S[curves[s].argmin()]),
                "median_error_at_zero_lag_bpm": float(curves[s][LAGS_S == 0][0]),
                "median_error_at_best_lag_bpm": float(curves[s].min()),
                "ppg_delay_from_beats_s": checks.ppg_delay_from_beats(rec),
                "wrist_motion_delay_s": checks.wrist_motion_delay(rec),
            }
        if s == PLOT_SUBJECT:
            signals_figure(rec, s, RESULTS / "figures" / f"signals_S{s}.png")
    lag_figure(LAGS_S, curves, RESULTS / "figures" / "label_lag.png")

    report = {
        "config": {
            "archive_sha256": ARCHIVE_SHA256,
            "timing_subjects": list(TUNING_SUBJECTS),
            "lags_s": [float(LAGS_S[0]), float(LAGS_S[-1]), float(LAGS_S[1] - LAGS_S[0])],
        },
        "total_windows": sum(r["labels"] for r in subjects.values()),
        "all_counts_match": all(r["counts_match"] for r in subjects.values()),
        "subjects": subjects,
    }
    path = RESULTS / "data_checks.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['total_windows']} windows, counts match: {report['all_counts_match']}")
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="wristbeat", description=__doc__)
    commands = {"data": data, "check-data": check_data}
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()
