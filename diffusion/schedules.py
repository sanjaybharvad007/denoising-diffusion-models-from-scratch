"""Noise schedules.

A schedule fixes ``alpha_bar[t]`` for t = 0 .. T-1: the share of signal
variance left after t + 1 noising steps. A noisy sample is

    x_t = sqrt(alpha_bar[t]) * x_0 + sqrt(1 - alpha_bar[t]) * noise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

SCHEDULES = ("linear", "cosine")


@dataclass(frozen=True)
class Schedule:
    name: str
    betas: torch.Tensor          # [T] float64
    alpha_bar: torch.Tensor      # [T] float64

    @property
    def T(self) -> int:
        return len(self.betas)

    def snr(self) -> torch.Tensor:
        """Signal-to-noise ratio at each step."""
        return self.alpha_bar / (1 - self.alpha_bar)


def make_schedule(name: str, T: int) -> Schedule:
    if T < 2:
        raise ValueError("a schedule needs at least 2 steps")
    if name == "linear":
        # Ho et al. (2020) used 1e-4 .. 0.02 over 1000 steps; scaling by 1000 / T keeps the total noise similar
        scale = 1000 / T
        betas = torch.linspace(1e-4 * scale, min(0.02 * scale, 0.999), T, dtype=torch.float64)
    elif name == "cosine":
        # Nichol & Dhariwal (2021): alpha_bar follows a squared cosine, which destroys signal more gradually
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
    else:
        raise ValueError(f"unknown schedule {name!r}; choose from {SCHEDULES}")
    return Schedule(name, betas, torch.cumprod(1 - betas, dim=0))
