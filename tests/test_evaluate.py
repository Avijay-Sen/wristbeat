import numpy as np
import pytest

from wristbeat.evaluate import (
    Scored,
    advantage,
    bland_altman,
    check_subjects_allowed,
    confidence_check,
    coverage_curve,
    summarize,
)


def scored(reference, error, activity):
    reference = np.asarray(reference, float)
    return Scored(reference + error, reference, np.asarray(activity))


def test_overall_mae_weights_subjects_equally():
    # Subject 2 has three times the windows; pooling windows would give 8, not 6.
    result = summarize({1: scored([70] * 2, 2, [1] * 2), 2: scored([70] * 6, -10, [1] * 6)})
    assert result["mae_per_subject"] == {1: 2, 2: 10}
    assert result["mae"] == 6


def test_activity_mae_averages_only_subjects_who_did_it():
    result = summarize(
        {
            1: scored([70, 70, 70], [1, 3, 9], [1, 1, 7]),
            2: scored([70, 70], [4, 4], [1, 1]),
        }
    )
    assert result["per_activity"]["sitting"] == {
        "mae": 3,
        "subjects": 2,
        "windows": 4,
        "mae_per_subject": {1: 2, 2: 4},
    }
    assert result["per_activity"]["walking"]["mae"] == 9
    assert result["per_activity"]["walking"]["subjects"] == 1
    assert "cycling" not in result["per_activity"]


def test_transitions_count_in_overall_and_have_their_own_row():
    result = summarize({1: scored([70, 70], [0, 10], [1, 0])})
    assert result["mae"] == 5
    assert result["per_activity"]["transition"]["mae"] == 10


def test_bland_altman_recovers_known_bias_and_spread():
    rng = np.random.default_rng(0)
    # Between-subject SD 3 and within-subject SD 4 combine to a total SD of 5.
    errors = [2 + rng.normal(0, 3) + rng.normal(0, 4, 200) for _ in range(2000)]
    result = bland_altman(errors)
    assert result["bias"] == pytest.approx(2, abs=0.2)
    assert result["lower"] == pytest.approx(2 - 1.96 * 5, abs=0.4)
    assert result["upper"] == pytest.approx(2 + 1.96 * 5, abs=0.4)


def test_bland_altman_sign_is_estimate_minus_reference():
    result = summarize({1: scored([70, 80], -5, [1, 1]), 2: scored([70, 80], -5, [1, 1])})
    assert result["bland_altman"]["bias"] == -5
    assert result["bland_altman"]["upper"] == pytest.approx(-5)


def test_missing_estimates_are_an_error_not_ignored():
    with pytest.raises(ValueError, match="finite"):
        summarize({1: scored([70, 70], [1, np.nan], [1, 1])})


def test_held_out_subjects_are_refused_before_the_freeze():
    check_subjects_allowed([1, 5])
    with pytest.raises(ValueError, match="held-out"):
        check_subjects_allowed([5, 6])


def test_held_out_subjects_need_explicit_approval():
    check_subjects_allowed([6, 15], approved=True)


def test_coverage_curve_drops_the_least_confident_windows():
    reference = np.full(10, 70.0)
    error = np.arange(10.0)
    data = {1: Scored(reference + error, reference, np.ones(10), confidence=1 - error / 10)}
    curve = coverage_curve(data)
    assert curve[0] == {"coverage": 1.0, "mae": 4.5, "subjects": 1, "lowest_subject_coverage": 1.0}
    assert curve[2]["coverage"] == pytest.approx(0.8)
    assert curve[2]["mae"] == pytest.approx(3.5)


def test_confidence_check_compares_stated_with_actual():
    reference = np.full(4, 70.0)
    estimate = reference + [0, 10, 4, 6]  # two of the four are within 5 bpm
    confidence = np.array([1.0, 0.95, 0.6, 0.6])
    scored = {1: Scored(estimate, reference, np.zeros(4, int), confidence)}
    middle, top, everything = confidence_check(scored)
    assert (middle["from"], middle["windows"], middle["actual"]) == (0.5, 2, 0.5)
    assert (top["from"], top["windows"], top["actual"]) == (0.9, 2, 0.5)
    assert everything["windows"] == 4
    assert everything["stated"] == pytest.approx(0.7875)


def test_confidence_interval_reflects_differences_between_subjects():
    same = {s: scored([70] * 5, 4, [1] * 5) for s in range(1, 6)}
    assert summarize(same)["mae_ci95"] == [4, 4]
    varied = {s: scored([70] * 5, s, [1] * 5) for s in range(1, 6)}
    low, high = summarize(varied)["mae_ci95"]
    assert 1 <= low < 3 < high <= 5


def test_advantage_is_baseline_error_minus_method_error():
    ours = summarize({1: scored([70, 70], 2, [1, 7]), 2: scored([70, 70], 9, [1, 7])})
    base = summarize({1: scored([70, 70], 10, [1, 7]), 2: scored([70, 70], 5, [1, 7])})
    result = advantage(ours, base)
    assert result["overall"]["mean_bpm"] == 2
    assert result["walking"]["subjects_better"] == 1
    assert result["walking"]["subjects"] == 2
