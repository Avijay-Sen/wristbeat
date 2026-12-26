import re
import shutil

import numpy as np
import pytest

from wristbeat.c_port import C_FOLDER, build, memory, parity_report, run_c
from wristbeat.classical import FROZEN, MOTION_HALF_G, SCORE_FLOOR
from wristbeat.data import Recording
from wristbeat.synth import synthesize

pytestmark = pytest.mark.skipif(
    not (shutil.which("cc") and shutil.which("make")), reason="needs a C compiler and make"
)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return build(tmp_path_factory.mktemp("c"))


def recording(*args, **kwargs):
    s = synthesize(*args, **kwargs)
    none = np.array([])
    return Recording(
        s.ppg.astype(np.float32), s.acc.astype(np.float32), none, s.window_hr_bpm, none, 0, none
    )


def test_c_constants_are_the_frozen_parameters():
    source = (C_FOLDER / "heart_rate.c").read_text()
    c = {k: float(v) for k, v in re.findall(r"#define (\w+) ([\d.e-]+)f\b", source)}
    assert c["SUPPRESSION"] == FROZEN.suppression
    assert c["HARMONIC"] == FROZEN.harmonic
    assert c["DRIFT_BPM"] == FROZEN.drift_bpm
    assert c["RESTART"] == FROZEN.restart
    assert c["SCORE_FLOOR"] == SCORE_FLOOR
    assert c["MOTION_HALF_G"] == MOTION_HALF_G
    # These two are written into the C code as formulas rather than constants.
    assert FROZEN.tilt == 1.5
    assert FROZEN.sharpness == 1.0


def test_r6_c_matches_python_on_synthetic_signals(built):
    people = {
        1: recording(120, 70, noise=0.3),
        2: recording(121, (60, 150), step_rate_bpm=110, motion=1, noise=0.5, seed=2),
        3: recording(120, 100, step_rate_bpm=104, motion=2, noise=1, seed=3),
        4: recording(9, 80, noise=0.1),
    }
    for name, r in parity_report(built, people).items():
        assert r["share_within_1_bpm"] >= 0.99, name
        # Stricter than R6: a slightly wrong constant can still agree on 99.9% of windows.
        assert r["max_difference_bpm"] < 0.01, name
        assert r["max_confidence_difference"] < 0.01, name


def test_recording_shorter_than_a_window_gives_no_output(built):
    rec = recording(8, 70)
    short = Recording(rec.ppg[:400], rec.acc[:200], *[rec.activity] * 3, 0, rec.activity)
    assert run_c(built, short)[0].shape[1] == 0


def test_r7_memory_is_static_and_within_64_kb(built):
    result = memory(built)
    assert result["total_kb"] <= 64
    assert result["stack_bytes_excluding_math_library"] > 0
