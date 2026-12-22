import io
import pickle
import zipfile

import numpy as np
import pytest

from wristbeat.data import convert, load, read_pickle


class RunsCode:
    def __reduce__(self):
        return print, ("this must never run",)


def fake_subject():
    return {
        "signal": {
            "wrist": {"BVP": np.arange(640.0)[:, None], "ACC": np.ones((320, 3))},
            "chest": {"ECG": np.zeros((7000, 1)), "ACC": np.ones((7000, 3))},
        },
        "activity": np.repeat([0.0, 7.0], 20)[:, None],
        "label": np.array([70.0, 71.5]),
        "rpeaks": np.array([10, 700], dtype=np.int32),
        "subject": "S1",
    }


def test_convert_and_load_round_trip(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("PPG_FieldStudy/S1/S1.pkl", pickle.dumps(fake_subject(), protocol=2))
    archive = tmp_path / "ppg_dalia.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("data.zip", inner.getvalue())

    convert(archive, tmp_path / "npz", subjects=[1], workers=1)
    rec = load(tmp_path / "npz", 1)

    np.testing.assert_array_equal(rec.ppg, np.arange(640))
    assert rec.acc.shape == (320, 3)
    np.testing.assert_array_equal(rec.activity, np.repeat([0, 7], 20))
    np.testing.assert_array_equal(rec.hr_bpm, [70.0, 71.5])
    np.testing.assert_array_equal(rec.rpeaks, [10, 700])
    assert rec.n_ecg == 7000
    assert rec.chest_motion.shape == (320,)


def test_pickle_that_names_other_code_is_refused(capsys):
    bad = fake_subject() | {"subject": RunsCode()}
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        read_pickle(io.BytesIO(pickle.dumps(bad, protocol=2)))
    assert capsys.readouterr().out == ""
