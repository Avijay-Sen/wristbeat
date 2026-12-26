"""The README and traceability table must quote the measured results, not remembered ones."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def result(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def numbers():
    held_out, cnn, c = result("classical_heldout"), result("cnn_comparison"), result("c_port")
    columns = [
        held_out["methods"]["Classical"],
        cnn["methods"]["CNN + tracking (5 people)"],
        held_out["methods"]["Naive spectral peak"],
        held_out["methods"]["Training-set mean"],
    ]
    walking = [m["per_activity"]["walking"]["mae"] for m in columns]
    return {
        "overall": [f"{m['mae']:.1f}" for m in columns],
        "walking": [f"{v:.1f}" for v in walking],
        "sitting": [f"{m['per_activity']['sitting']['mae']:.1f}" for m in columns],
        "network_14": f"{cnn['methods']['CNN + tracking (14 people)']['mae']:.1f}",
        "network_alone": f"{cnn['methods']['CNN alone (5 people)']['mae']:.1f}",
        "network_all_15": f"{cnn['all_15_leave_one_out_mae']['tracked']:.1f}",
        "no_tracking": f"{held_out['methods']['No tracking']['mae']:.1f}",
        "no_suppression": f"{held_out['methods']['No motion suppression']['mae']:.1f}",
        "confident": f"{held_out['coverage'][2]['mae']:.1f}",
        "ram": f"{c['memory']['total_kb']:.1f} KB",
        "windows": f"{c['parity']['with_tracking']['windows']:,}",
        "parity": c["parity"]["with_tracking"]["share_within_1_bpm"],
        "limits": [
            f"{m['bland_altman']['lower']:+.1f} to {m['bland_altman']['upper']:+.1f}"
            for m in columns
        ],
        "confidence": {
            name: {(g["from"], g["to"]): g for g in cnn["confidence_check"][name]}
            for name in ("Classical (5 people)", "CNN + tracking (5 people)")
        },
        "against_guessing": [
            cnn["advantage_over_guessing"][name]["walking"]
            for name in ("Classical (5 people)", "CNN + tracking (5 people)")
        ],
        "parameters": f"{result('speed')['cnn_parameters']:,}",
    }


def test_readme_numbers_match_results(numbers):
    text = " ".join((ROOT / "README.md").read_text().replace("*", "").split())
    n = numbers
    for row, key in (("Overall", "overall"), ("Walking (9 people)", "walking")):
        assert f"| {row} | {' | '.join(n[key])} |" in text
    assert f"| Sitting | {' | '.join(n['sitting'])} |" in text
    assert f"| 95% limits of agreement | {' | '.join(n['limits'])} |" in text
    classical, network = n["confidence"].values()
    guess_classical, guess_network = n["against_guessing"]
    for claim in (
        f"it averages {classical[0, 1]['stated']:.0%}, and {classical[0, 1]['actual']:.0%} of",
        f"it averages {network[0, 1]['stated']:.0%}, but {network[0, 1]['actual']:.0%} are",
        f"says about {network[0.7, 0.8]['stated']:.0%}, it is right "
        f"{network[0.7, 0.8]['actual']:.0%} of the time",
        f"Both are {guess_classical['mean_bpm']:.1f} bpm better",
        f"({guess_classical['ci95'][0]:.1f} to {guess_classical['ci95'][1]:.1f} for the classical "
        f"method, {guess_network['ci95'][0]:.1f} to {guess_network['ci95'][1]:.1f} for the network",
        f"with {n['overall'][0]} bpm mean error across 10 held-out people",
        f"C core that needs {n['ram']} of RAM",
        f"lowers the error to {n['overall'][1]} bpm",
        f"Trained on 14 people, the network reaches {n['network_14']}.",
        f"the network's error is {n['network_alone']} and the classical method's is "
        f"{n['no_tracking']}",
        f"error is {n['no_suppression']} instead of {n['overall'][0]}",
        f"from {n['overall'][0]} to {n['confident']}",
        f"against {n['parameters']} parameters",
        f"on all {n['windows']} windows",
        f"network + tracking | {n['network_all_15']} |",
    ):
        assert claim in text, claim
    assert n["parity"] == 1
    assert guess_classical["mean_bpm"] == pytest.approx(guess_network["mean_bpm"], abs=0.05)


def test_traceability_numbers_match_results(numbers):
    text = (ROOT / "docs" / "traceability.md").read_text()
    n = numbers
    for claim in (
        f"{n['overall'][0]} against {n['overall'][2]} and {n['overall'][3]} bpm",
        f"{n['walking'][0]} against {n['walking'][2]} and {n['walking'][3]} bpm",
        f"{n['confident']} against {n['overall'][0]} bpm",
        f"100% of {n['windows']} windows",
        f"{n['ram']} including stack",
    ):
        assert claim in text, claim


def test_every_requirement_in_the_plan_is_traced():
    plan = (ROOT / "PLAN.md").read_text()
    traced = (ROOT / "docs" / "traceability.md").read_text()
    ids = [f"R{i}" for i in range(1, 9)]
    assert all(f"| {i} |" in plan and f"| {i} |" in traced for i in ids)


def test_links_point_to_existing_files():
    import re

    for page in ("README.md", "docs/traceability.md"):
        path = ROOT / page
        for target in re.findall(r"\]\(([^)#]+)\)", path.read_text()):
            if not target.startswith("http"):
                assert (path.parent / target).exists(), f"{page}: {target}"
