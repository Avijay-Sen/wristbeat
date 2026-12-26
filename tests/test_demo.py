from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from wristbeat.classical import estimate
from wristbeat.data import Recording
from wristbeat.demo import (
    HARD_CASE,
    analyze,
    choose_excerpts,
    load_excerpts,
    save_animation,
    save_excerpts,
)
from wristbeat.synth import synthesize
from wristbeat.windows import ACC_FS, PPG_FS, cut_windows

APP = Path(__file__).parents[1] / "app" / "demo.py"


def recording(bpm):
    s = synthesize(400, bpm, noise=0.2)
    # 100 s sitting, 200 s walking, 100 s sitting, at 4 labels per second
    activity = np.repeat([1, 7, 1], [400, 800, 400])
    none = np.array([])
    return Recording(s.ppg, s.acc, activity, s.window_hr_bpm, none, 0, none)


def test_excerpts_follow_the_rule_and_survive_saving(tmp_path):
    people = {6: recording(60), 7: recording(80), 8: recording(100)}
    errors = {"6": 9.0, "7": 1.0, "8": 5.0}
    cases = choose_excerpts(people, {"walking": {"mae_per_subject": errors}})
    assert {t: c.subject for t, c in cases.items()} == {"Walking": 8, HARD_CASE: 6}
    save_excerpts(cases, tmp_path / "e.npz")
    for title, case in load_excerpts(tmp_path / "e.npz").items():
        assert case.subject == cases[title].subject
        np.testing.assert_array_equal(case.ppg, cases[title].ppg)
        # One window per label, and the labels belong to these samples.
        assert len(cut_windows(case.ppg, PPG_FS)) == len(case.hr_bpm)
        assert len(cut_windows(case.acc, ACC_FS)) == len(case.hr_bpm)
        assert analyze(case).mae < 2


def test_analysis_is_the_real_method():
    s = recording(75)
    cases = choose_excerpts({6: s}, {"walking": {"mae_per_subject": {"6": 1.0}}})
    case = cases["Walking"]
    expected = estimate(cut_windows(case.ppg, PPG_FS), cut_windows(case.acc, ACC_FS))
    np.testing.assert_array_equal(analyze(case).estimate, expected[0])


def test_animation_is_written(tmp_path):
    case = choose_excerpts({6: recording(75)}, {"walking": {"mae_per_subject": {"6": 1.0}}})
    save_animation("Walking", case["Walking"], tmp_path / "demo.gif", every=60)
    assert (tmp_path / "demo.gif").stat().st_size > 0


def test_app_runs_for_every_bundled_excerpt():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    for title in app.selectbox[0].options:
        app.selectbox[0].select(title).run()
        assert not app.exception
        assert len(app.metric) == 4
        assert bool(app.warning) == (title == HARD_CASE)
