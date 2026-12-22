import numpy as np
import pytest
import torch

from wristbeat.cnn import LEAVE_ONE_OUT, TRAINED_ON_FIVE, WITHIN_TUNING, WITHIN_TUNING_NO_SPEED
from wristbeat.cnn_report import compare, comparison_tables, count_multiplications
from wristbeat.data import SUBJECTS, Recording
from wristbeat.model import PulseNet
from wristbeat.synth import synthesize


def test_comparison_uses_the_right_run_for_each_column():
    recordings, estimates = {}, {}
    # A constant error per run makes it obvious if columns are swapped.
    errors = {TRAINED_ON_FIVE: 3, LEAVE_ONE_OUT: 2, WITHIN_TUNING: 5, WITHIN_TUNING_NO_SPEED: 7}
    for s in SUBJECTS:
        rec = synthesize(40, 60 + s, noise=0.3, seed=s)
        n = len(rec.window_hr_bpm)
        activity = np.repeat([1, 7], 80)
        recordings[s] = Recording(
            rec.ppg, rec.acc, activity, rec.window_hr_bpm, np.array([]), 0, np.array([])
        )
        for run, error in errors.items():
            for seed in range(3):
                for kind, factor in (("alone", 2), ("tracked", 1)):
                    bpm = rec.window_hr_bpm + error * factor + seed
                    estimates[f"{run}/{seed}/{s}/{kind}"] = np.stack([bpm, np.linspace(0, 1, n)])
    report = compare(estimates, recordings)
    mae = {name: m["mae"] for name, m in report["methods"].items()}
    assert mae["CNN alone (5 people)"] == pytest.approx(6)
    assert mae["CNN + tracking (5 people)"] == pytest.approx(3)
    assert mae["CNN + tracking (14 people)"] == pytest.approx(2)
    assert report["mae_by_seed"]["CNN + tracking (14 people)"] == pytest.approx([2, 3, 4])
    assert report["within_subjects_1_to_5_mae"][WITHIN_TUNING]["tracked"] == pytest.approx(5)
    assert set(report["methods"]["CNN alone (5 people)"]["mae_per_subject"]) == set(range(6, 16))
    assert "| CNN + tracking (14 people) | 2.0 | 3.0 | 4.0 |" in comparison_tables(report)


def test_multiplication_count_for_the_first_layer_is_included():
    net = PulseNet()
    first_layer = 4 * 9 * 32 * 256
    assert count_multiplications(net) > first_layer
    assert torch.is_grad_enabled()
