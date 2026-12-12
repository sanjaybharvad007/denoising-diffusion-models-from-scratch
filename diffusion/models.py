"""Denoisers: networks that take a noisy sample and a step index and predict the training target."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion.data import NUM_CLASSES

NULL_CLASS = NUM_CLASSES         # the label used for "no class given"


@dataclass(frozen=True)
class ModelConfig:
    width: int = 32
    seed: int = 0

    def __post_init__(self):
        if self.width < 8 or self.width % 8:
            raise ValueError("width must be a positive multiple of 8")


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """Sinusoidal features of the step index, ``[B, dim]``."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
    angles = t.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


def fourier_features(x: torch.Tensor, octaves: int = 5) -> torch.Tensor:
    """``[B, d]`` coordinates -> the coordinates plus sines and cosines at ``octaves`` doubling frequencies.

    An MLP fed raw coordinates learns smooth functions first and sharp ones
    very slowly; a thin ring or the edge of a square needs sharp ones.
    """
    scaled = x[:, :, None] * (math.pi * 2.0 ** torch.arange(octaves, dtype=x.dtype))[None, None, :]
    return torch.cat([x, torch.sin(scaled).flatten(1), torch.cos(scaled).flatten(1)], dim=1)


class PointDenoiser(nn.Module):
    """MLP for 2-D points. Unconditional: the label argument is accepted and ignored."""

    def __init__(self, cfg: ModelConfig, octaves: int = 5):
        super().__init__()
        torch.manual_seed(cfg.seed)
        self.cfg, self.octaves = cfg, octaves
        d = cfg.width * 4
        self.net = nn.Sequential(nn.Linear(2 + 4 * octaves + cfg.width, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(),
                                 nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2))

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(torch.cat([fourier_features(x, self.octaves), timestep_embedding(t, self.cfg.width)], dim=1))
