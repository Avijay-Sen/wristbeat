"""Small 1D convolutional network that estimates heart rate from one 8 s window.

It outputs a probability for each candidate rate, on the same grid as the classical method,
so the same tracking step can follow either one.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from wristbeat.data import Recording
from wristbeat.dsp import MAX_BPM, MIN_BPM, PAD_S
from wristbeat.windows import ACC_FS, PPG_FS, STEP_S, WINDOW_S, cut_windows

FS = ACC_FS  # both signals are fed in at 32 Hz, well above twice the 4 Hz pulse limit
SIZE, STEP = WINDOW_S * FS, STEP_S * FS
BPM = np.arange(MIN_BPM * PAD_S // 60, MAX_BPM * PAD_S // 60 + 1) * 60 / PAD_S


@dataclass(frozen=True)
class Settings:
    """Chosen by leave-one-subject-out tests within subjects 1-5 (see docs/design.md)."""

    epochs: int = 10
    batch: int = 256
    learning_rate: float = 2e-3
    weight_decay: float = 1e-2
    label_width_bpm: float = 2.0  # neighboring rates get partial credit
    speed_share: float = 0.5  # share of training windows played faster or slower
    slowest: float = 0.7
    fastest: float = 1.6


SETTINGS = Settings()


class PulseNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers, channels = [], 4  # PPG and three acceleration axes
        for out, kernel in ((32, 9), (32, 9), (48, 9), (48, 9), (64, 5)):
            layers += [
                nn.Conv1d(channels, out, kernel, padding=kernel // 2),
                nn.BatchNorm1d(out),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            channels = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(channels * SIZE // 2**5, 48),
            nn.ReLU(),
            nn.Linear(48, len(BPM)),
        )

    def forward(self, x):
        return self.head(self.features(x))


def leave_one_out_splits(subjects: Iterable[int]) -> list[tuple[int, tuple[int, ...]]]:
    """(test subject, training subjects) pairs. Splitting is by person, never by window."""
    subjects = tuple(subjects)
    return [(s, tuple(t for t in subjects if t != s)) for s in subjects]


def best_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def to_stream(rec: Recording) -> np.ndarray:
    """PPG and acceleration as (4, samples) at 32 Hz. PPG samples are averaged in pairs."""
    pairs = PPG_FS // FS
    ppg = rec.ppg[: len(rec.ppg) // pairs * pairs].reshape(-1, pairs).mean(axis=1)
    return np.concatenate([ppg[None], rec.acc.T]).astype(np.float32)


def _normalize(x: torch.Tensor) -> torch.Tensor:
    """Scale each window alone. Acceleration keeps its size, which says how much motion."""
    x = x - x.mean(dim=2, keepdim=True)
    ppg = x[:, :1] / (x[:, :1].std(dim=2, keepdim=True) + 1e-3)
    return torch.cat([ppg, 3 * x[:, 1:]], dim=1)


def network_inputs(rec: Recording) -> torch.Tensor:
    windows = cut_windows(to_stream(rec).T, FS)
    return _normalize(torch.tensor(windows.transpose(0, 2, 1).copy()))


def stretched_batch(stream, starts, limits, labels, factors):
    """Cut windows played at a different speed, with labels scaled to match.

    People differ in heart rate range, and the network cannot output rates it never saw.
    Speeding up a window by 1.4 turns a real 100 bpm example into a realistic 140 bpm one.
    limits holds the first and last-plus-one sample of each window's own recording.
    """
    offsets = torch.arange(SIZE, device=stream.device) - (SIZE - 1) / 2
    centers = starts[:, None] + (SIZE - 1) / 2
    position = centers + factors[:, None] * offsets
    fits = (position[:, 0] >= limits[:, 0]) & (position[:, -1] <= limits[:, 1] - 2)
    factors = torch.where(fits, factors, torch.ones_like(factors))
    position = centers + factors[:, None] * offsets
    left = position.floor().long()
    right = (left + 1).clamp(max=stream.shape[1] - 1)
    weight = position - left
    x = stream[:, left] * (1 - weight) + stream[:, right] * weight
    return _normalize(x.permute(1, 0, 2)), labels * factors


def _random_factors(labels, settings: Settings):
    n, device = len(labels), labels.device
    low, high = np.log(settings.slowest), np.log(settings.fastest)
    factors = torch.exp(low + (high - low) * torch.rand(n, device=device))
    unchanged = torch.rand(n, device=device) >= settings.speed_share
    factors = torch.where(unchanged, torch.ones_like(factors), factors)
    return factors.clamp((MIN_BPM + 5) / labels, (MAX_BPM - 5) / labels)


def _loss(logits, labels, grid, width):
    target = torch.softmax(-0.5 * ((grid - labels[:, None]) / width) ** 2, dim=1)
    return -(target * functional.log_softmax(logits, dim=1)).sum(dim=1).mean()


def train(
    recordings: dict[int, Recording],
    settings: Settings = SETTINGS,
    seed: int = 0,
    device: str | None = None,
) -> PulseNet:
    """Train on exactly the recordings given, for a fixed number of epochs."""
    device = device or best_device()
    torch.manual_seed(seed)
    starts, limits, base = [], [], 0
    streams = [to_stream(rec) for rec in recordings.values()]
    for stream, rec in zip(streams, recordings.values(), strict=True):
        n = len(rec.hr_bpm)
        starts.append(base + STEP * np.arange(n))
        limits.append(np.tile([base, base + stream.shape[1]], (n, 1)))
        base += stream.shape[1]
    stream = torch.tensor(np.concatenate(streams, axis=1), device=device)
    starts = torch.tensor(np.concatenate(starts), device=device)
    limits = torch.tensor(np.concatenate(limits), device=device)
    labels = np.concatenate([rec.hr_bpm for rec in recordings.values()]).astype(np.float32)
    labels = torch.tensor(labels, device=device)
    grid = torch.tensor(BPM, dtype=torch.float32, device=device)

    net = PulseNet().to(device).train()
    batches = len(labels) // settings.batch
    optimizer = torch.optim.AdamW(
        net.parameters(), settings.learning_rate, weight_decay=settings.weight_decay
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, settings.learning_rate, total_steps=settings.epochs * batches
    )
    for _ in range(settings.epochs):
        order = torch.randperm(len(labels)).to(device)
        for i in order[: batches * settings.batch].split(settings.batch):
            factors = _random_factors(labels[i], settings)
            x, y = stretched_batch(stream, starts[i], limits[i], labels[i], factors)
            loss = _loss(net(x), y, grid, settings.label_width_bpm)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return net.eval()


@torch.no_grad()
def predict(net: PulseNet, inputs: torch.Tensor) -> np.ndarray:
    """Probability of each rate in BPM, one row per window."""
    device = next(net.parameters()).device
    out = [torch.softmax(net(x.to(device)), dim=1).cpu() for x in inputs.split(2048)]
    return torch.cat(out).numpy()
