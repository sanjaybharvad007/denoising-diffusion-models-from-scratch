"""The forward process and the three things a denoiser can be trained to predict.

Given ``x_t = a * x_0 + s * eps`` with ``a = sqrt(alpha_bar)`` and ``s = sqrt(1 - alpha_bar)``:

    eps   the noise that was added                  (Ho et al., 2020)
    x0    the clean sample
    v     a * eps - s * x_0                         (Salimans & Ho, 2022)

Any one determines the other two given x_t, so they are equivalent in what
they can express and differ only in how errors at different noise levels are
weighted by a squared-error loss.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from diffusion.schedules import SCHEDULES, Schedule, make_schedule

TARGETS = ("eps", "x0", "v")


@dataclass(frozen=True)
class DiffusionConfig:
    T: int = 200
    schedule: str = "cosine"
    target: str = "eps"

    def __post_init__(self):
        if self.target not in TARGETS:
            raise ValueError(f"unknown target {self.target!r}; choose from {TARGETS}")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"unknown schedule {self.schedule!r}; choose from {SCHEDULES}")


class Diffusion:
    def __init__(self, cfg: DiffusionConfig):
        self.cfg = cfg
        self.schedule: Schedule = make_schedule(cfg.schedule, cfg.T)
        self.sqrt_ab = self.schedule.alpha_bar.sqrt().float()
        self.sqrt_1m_ab = (1 - self.schedule.alpha_bar).sqrt().float()

    @property
    def T(self) -> int:
        return self.cfg.T

    def _coef(self, values: torch.Tensor, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return values[t].view(-1, *[1] * (like.dim() - 1))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Noise clean samples to step ``t`` (one step index per sample)."""
        return self._coef(self.sqrt_ab, t, x0) * x0 + self._coef(self.sqrt_1m_ab, t, x0) * noise

    def target(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """What the network should output for this sample, under the configured target."""
        if self.cfg.target == "eps":
            return noise
        if self.cfg.target == "x0":
            return x0
        return self._coef(self.sqrt_ab, t, x0) * noise - self._coef(self.sqrt_1m_ab, t, x0) * x0

    def to_x0_eps(self, x_t: torch.Tensor, t: torch.Tensor, output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert a network output into its implied clean sample and noise."""
        a, s = self._coef(self.sqrt_ab, t, x_t), self._coef(self.sqrt_1m_ab, t, x_t)
        if self.cfg.target == "eps":
            return (x_t - s * output) / a, output
        if self.cfg.target == "x0":
            return output, (x_t - a * output) / s
        return a * x_t - s * output, s * x_t + a * output
