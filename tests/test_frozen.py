import json
from pathlib import Path

import pytest

from wristbeat.classical import FROZEN
from wristbeat.cli import classical, main
from wristbeat.experiments import ABLATIONS

TUNING = Path(__file__).parents[1] / "results" / "parameter_search.json"


def test_frozen_parameters_are_the_tuning_result():
    search = json.loads(TUNING.read_text())
    assert vars(FROZEN) == search["best_params"]
    used = {name: vars(o["params"]) for name, o in ABLATIONS.items() if o}
    assert used == {name: a["params"] for name, a in search["ablations"].items()}


def test_held_out_scoring_is_refused_without_approval(monkeypatch):
    with pytest.raises(ValueError, match="held-out"):
        classical(subjects=(6,))
    monkeypatch.setattr("sys.argv", ["wristbeat", "held-out"])
    with pytest.raises(SystemExit):
        main()
