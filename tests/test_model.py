import numpy as np
import pytest
import torch

from wristbeat.cnn import LEAVE_ONE_OUT, plan_runs
from wristbeat.data import SUBJECTS, TUNING_SUBJECTS, Recording
from wristbeat.model import (
    BPM,
    FS,
    SETTINGS,
    PulseNet,
    Settings,
    leave_one_out_splits,
    network_inputs,
    predict,
    stretched_batch,
    to_stream,
    train,
)
from wristbeat.synth import synthesize


def recording(bpm, seconds=60, **kwargs):
    s = synthesize(seconds, bpm, **kwargs)
    empty = np.array([])
    return Recording(s.ppg, s.acc, empty, s.window_hr_bpm, empty, 0, empty)


def test_r4_splits_never_train_on_the_test_subject():
    splits = leave_one_out_splits(SUBJECTS)
    assert [test for test, _ in splits] == list(SUBJECTS)
    for test, training in splits:
        assert test not in training
        assert len(training) == len(SUBJECTS) - 1


def test_r4_changing_the_test_subject_cannot_change_training():
    # Train twice, with different data for the left-out subject. The weights must be equal.
    quick = Settings(epochs=1, batch=16)
    weights = []
    for left_out_bpm in (60, 180):
        people = {1: recording(70), 2: recording(90), 3: recording(left_out_bpm)}
        _, training = leave_one_out_splits(people)[2]
        net = train({s: people[s] for s in training}, quick, device="cpu")
        weights.append(torch.cat([p.flatten() for p in net.parameters()]))
    assert torch.equal(*weights)


def test_network_is_under_100k_parameters():
    assert sum(p.numel() for p in PulseNet().parameters()) < 100_000


def test_inputs_match_windows_and_ignore_the_future():
    rec = recording(70, step_rate_bpm=100, motion=1)
    x = network_inputs(rec)
    assert x.shape == (len(rec.hr_bpm), 4, 8 * FS)
    cut = Recording(rec.ppg[: 20 * 64], rec.acc[: 20 * 32], *[rec.activity] * 3, 0, rec.activity)
    torch.testing.assert_close(network_inputs(cut), x[:7])


@pytest.mark.parametrize("factor", [0.8, 1.0, 1.4])
def test_speed_change_scales_signal_and_label_together(factor):
    rec = recording(80, seconds=40)
    stream = torch.tensor(to_stream(rec))
    x, label = stretched_batch(
        stream, starts=torch.tensor([10 * FS]), limits=torch.tensor([[0, stream.shape[1]]]),
        labels=torch.tensor([80.0]), factors=torch.tensor([factor]),
    )  # fmt: skip
    assert label.item() == pytest.approx(80 * factor)
    spectrum = np.abs(np.fft.rfft(x[0, 0].numpy() * np.hanning(8 * FS), 8192))
    peak_bpm = np.fft.rfftfreq(8192, 1 / FS)[spectrum.argmax()] * 60
    assert peak_bpm == pytest.approx(80 * factor, abs=2)


def test_speed_change_that_would_leave_the_recording_is_skipped():
    stream = torch.tensor(to_stream(recording(80, seconds=10)))
    _, label = stretched_batch(
        stream, starts=torch.tensor([0]), limits=torch.tensor([[0, stream.shape[1]]]),
        labels=torch.tensor([80.0]), factors=torch.tensor([1.5]),
    )  # fmt: skip
    assert label.item() == 80


def test_network_learns_a_synthetic_pulse():
    people = {i: recording(b, 120, noise=0.2, seed=i) for i, b in enumerate(range(50, 160, 10))}
    net = train(people, Settings(epochs=25, batch=32), device="cpu")
    test = recording(97, noise=0.2, seed=99)
    probabilities = predict(net, network_inputs(test))
    assert probabilities.shape == (len(test.hr_bpm), len(BPM))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-4)
    assert np.abs(BPM[probabilities.argmax(axis=1)] - 97).mean() < 8


def test_default_settings_are_recorded_values():
    assert Settings() == SETTINGS


def test_r4_every_planned_run_keeps_test_and_training_people_apart():
    runs = plan_runs()
    for name, _, tests, training in runs:
        assert not set(tests) & set(training)
        if name != LEAVE_ONE_OUT:
            assert set(training) <= set(TUNING_SUBJECTS)
    tested = [
        t for name, seed, tests, _ in runs if (name, seed) == (LEAVE_ONE_OUT, 0) for t in tests
    ]
    assert tested == list(SUBJECTS)
