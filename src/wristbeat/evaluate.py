"""Error metrics. Errors are always estimate minus ECG reference, in bpm."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from wristbeat.data import ACTIVITIES, TUNING_SUBJECTS


@dataclass(frozen=True)
class Scored:
    """One subject's estimates with the matching reference and activity codes."""

    estimate: np.ndarray
    reference: np.ndarray
    activity: np.ndarray
    confidence: np.ndarray | None = None

    @property
    def error(self) -> np.ndarray:
        return self.estimate - self.reference


def check_subjects_allowed(subjects: Iterable[int], approved: bool = False) -> None:
    """Stop held-out subjects from being scored by accident before the Phase 3 freeze."""
    held_out = sorted(set(subjects) - set(TUNING_SUBJECTS))
    if held_out and not approved:
        raise ValueError(f"subjects {held_out} are held-out until parameters are frozen")


def summarize(scored: dict[int, Scored]) -> dict:
    """MAE per subject and activity, plus Bland-Altman statistics.

    MAE is computed per subject and then averaged, so a longer recording does not count
    more. Windows overlap by 6 s, so the number of windows overstates the evidence; the
    number of subjects is the honest sample size.
    """
    for subject, s in scored.items():
        if not np.isfinite(s.error).all():
            raise ValueError(f"subject {subject} has errors that are not finite")
    per_subject = {k: float(np.abs(s.error).mean()) for k, s in scored.items()}
    return {
        "mae": float(np.mean(list(per_subject.values()))),
        "mae_ci95": _bootstrap_ci(np.array(list(per_subject.values()))),
        "mae_per_subject": per_subject,
        "per_activity": _per_activity(scored),
        "bland_altman": bland_altman([s.error for s in scored.values()]),
    }


def _bootstrap_ci(per_subject: np.ndarray, draws: int = 10_000, seed: int = 0) -> list[float]:
    """95% interval for the mean, resampling subjects because windows are not independent."""
    rng = np.random.default_rng(seed)
    means = rng.choice(per_subject, (draws, len(per_subject))).mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def advantage(method: dict, baseline: dict) -> dict:
    """How much lower a method's error is than a baseline's, compared person by person."""
    out = {}
    pairs = {"overall": (method, baseline)}
    if "walking" in method["per_activity"]:
        pairs["walking"] = (method["per_activity"]["walking"], baseline["per_activity"]["walking"])
    for name, (ours, theirs) in pairs.items():
        ours, theirs = ours["mae_per_subject"], theirs["mae_per_subject"]
        gain = np.array([theirs[k] - ours[k] for k in ours])
        out[name] = {
            "mean_bpm": float(gain.mean()),
            "ci95": _bootstrap_ci(gain),
            "subjects_better": int((gain > 0).sum()),
            "subjects": len(gain),
        }
    return out


def coverage_curve(scored: dict[int, Scored]) -> list[dict]:
    """MAE when only the most confident share of windows is kept, from 100% down to 10%.

    One confidence threshold applies to everyone, as on a real device, so some subjects lose
    more windows than others. The lowest share kept for any subject is reported too.
    """
    confidence = np.sort(np.concatenate([s.confidence for s in scored.values()]))
    curve = []
    for percent in range(100, 0, -10):
        threshold = confidence[round(len(confidence) * (1 - percent / 100))]
        keep = [s.confidence >= threshold for s in scored.values()]
        mae = [
            np.abs(s.error[k]).mean() for s, k in zip(scored.values(), keep, strict=True) if k.any()
        ]
        curve.append(
            {
                "coverage": float(np.concatenate(keep).mean()),
                "mae": float(np.mean(mae)),
                "subjects": len(mae),
                "lowest_subject_coverage": float(min(k.mean() for k in keep)),
            }
        )
    return curve


def confidence_check(scored: dict[int, Scored], within_bpm: float = 5) -> list[dict]:
    """Is confidence honest? It claims to be the chance of being within 5 bpm of the truth.

    Windows are grouped by stated confidence, then compared with how often that was true.
    """
    confidence = np.concatenate([s.confidence for s in scored.values()])
    correct = np.concatenate([np.abs(s.error) <= within_bpm for s in scored.values()])
    out = []
    for low, high in ((0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1), (0, 1)):
        # The top group includes exactly 1. The last group is every window.
        chosen = (confidence >= low) & ((confidence < high) | (high == 1))
        if chosen.any():
            stated, actual = confidence[chosen].mean(), correct[chosen].mean()
            row = {"from": low, "to": high, "windows": int(chosen.sum())}
            out.append(row | {"stated": float(stated), "actual": float(actual)})
    return out


def _per_activity(scored: dict[int, Scored]) -> dict:
    out = {}
    for code, name in ACTIVITIES.items():
        by_subject = {k: np.abs(s.error[s.activity == code]) for k, s in scored.items()}
        by_subject = {k: e for k, e in by_subject.items() if len(e)}
        errors = list(by_subject.values())
        if errors:
            out[name] = {
                "mae": float(np.mean([e.mean() for e in errors])),
                "subjects": len(errors),
                "windows": sum(map(len, errors)),
                "mae_per_subject": {k: float(e.mean()) for k, e in by_subject.items()},
            }
    return out


def bland_altman(errors: Sequence[np.ndarray]) -> dict:
    """Bias and 95% limits of agreement for repeated measurements per subject.

    Windows from one person are alike, so the variance is split into within-subject and
    between-subject parts by one-way ANOVA and added up (Bland and Altman 2007). The limits
    assume roughly normal errors, so the observed 2.5th and 97.5th percentiles are given too.
    """
    pooled = np.concatenate(errors)
    sizes = np.array([len(e) for e in errors])
    means = np.array([e.mean() for e in errors])
    n, k = len(pooled), len(errors)
    bias = pooled.mean()
    within = sum(((e - m) ** 2).sum() for e, m in zip(errors, means, strict=True)) / max(n - k, 1)
    between = 0.0
    if k > 1:
        mean_square = (sizes * (means - bias) ** 2).sum() / (k - 1)
        effective_size = (n - (sizes**2).sum() / n) / (k - 1)
        between = max(0.0, (mean_square - within) / effective_size)
    half_width = 1.96 * np.sqrt(within + between)
    low, high = np.percentile(pooled, [2.5, 97.5])
    return {
        "bias": float(bias),
        "lower": float(bias - half_width),
        "upper": float(bias + half_width),
        "observed_p2_5": float(low),
        "observed_p97_5": float(high),
    }


def markdown_table(methods: dict[str, dict]) -> str:
    """Tables of MAE and agreement, one column per method."""
    names = list(methods)
    results = list(methods.values())
    header = f"| | {' | '.join(names)} |\n|---|{'---|' * len(names)}\n"

    def row(label, values, fmt="{:.1f}"):
        return f"| {label} | {' | '.join(fmt.format(v) for v in values)} |\n"

    text = "## Mean absolute error (bpm)\n\n" + header
    text += row("**Overall, mean of subjects**", [r["mae"] for r in results], "**{:.1f}**")
    intervals = ["{:.1f} to {:.1f}".format(*r["mae_ci95"]) for r in results]
    text += row("95% interval across subjects", intervals, "{}")
    for subject in results[0]["mae_per_subject"]:
        text += row(f"Subject {subject}", [r["mae_per_subject"][subject] for r in results])
    text += "\n## Mean absolute error by activity (bpm)\n\n" + header
    for activity in results[0]["per_activity"]:
        text += row(activity.capitalize(), [r["per_activity"][activity]["mae"] for r in results])
    text += "\n## Agreement with ECG (bpm, estimate minus reference)\n\n" + header
    labels = {
        "bias": "Bias",
        "lower": "Lower 95% limit of agreement",
        "upper": "Upper 95% limit of agreement",
        "observed_p2_5": "Observed 2.5th percentile",
        "observed_p97_5": "Observed 97.5th percentile",
    }
    for key, label in labels.items():
        text += row(label, [r["bland_altman"][key] for r in results], "{:+.1f}")
    return text


def coverage_table(curve: list[dict]) -> str:
    text = "\n## Error when low-confidence windows are rejected\n\n"
    text += "| Windows kept | MAE (bpm) | Lowest share kept for any subject |\n|---|---|---|\n"
    for point in curve:
        text += (
            f"| {point['coverage']:.0%} | {point['mae']:.1f} "
            f"| {point['lowest_subject_coverage']:.0%} |\n"
        )
    return text


def advantage_table(advantages: dict[str, dict]) -> str:
    text = "\n## How much lower the classical method's error is (bpm)\n\n"
    text += (
        "| Compared with | Where | Mean | 95% interval | Subjects better |\n|---|---|---|---|---|\n"
    )
    for baseline, places in advantages.items():
        for place, r in places.items():
            low, high = r["ci95"]
            text += (
                f"| {baseline} | {place.capitalize()} | {r['mean_bpm']:.1f} "
                f"| {low:.1f} to {high:.1f} | {r['subjects_better']} of {r['subjects']} |\n"
            )
    return text
