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


class ResBlock(nn.Module):
    """Two 3x3 convolutions with a skip connection; the conditioning vector is added between them."""

    def __init__(self, c_in: int, c_out: int, d_emb: int):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.emb = nn.Linear(d_emb, c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class DigitDenoiser(nn.Module):
    """A two-level U-Net for 1x8x8 images, conditioned on the step and on a class label.

    The label ``NULL_CLASS`` means "unconditional". Training replaces some
    labels with it so that one network learns both the conditional and the
    unconditional model, which is what classifier-free guidance needs.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        torch.manual_seed(cfg.seed)
        self.cfg = cfg
        c, d = cfg.width, cfg.width * 4
        self.time = nn.Sequential(nn.Linear(c, d), nn.SiLU(), nn.Linear(d, d))
        self.label = nn.Embedding(NUM_CLASSES + 1, d)
        self.stem = nn.Conv2d(1, c, 3, padding=1)
        self.down = ResBlock(c, c, d)                  # 8x8
        self.mid1 = ResBlock(c, 2 * c, d)              # 4x4
        self.mid2 = ResBlock(2 * c, 2 * c, d)          # 4x4
        self.up = ResBlock(3 * c, c, d)                # 8x8, after concatenating the skip
        self.out_norm, self.out = nn.GroupNorm(8, c), nn.Conv2d(c, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        if y is None:
            y = torch.full((x.shape[0],), NULL_CLASS, dtype=torch.long)
        emb = self.time(timestep_embedding(t, self.cfg.width)) + self.label(y)
        skip = self.down(self.stem(x), emb)
        h = self.mid2(self.mid1(F.avg_pool2d(skip, 2), emb), emb)
        h = self.up(torch.cat([F.interpolate(h, scale_factor=2.0, mode="nearest"), skip], dim=1), emb)
        return self.out(F.silu(self.out_norm(h)))


def build_model(dataset_is_points: bool, cfg: ModelConfig) -> nn.Module:
    return PointDenoiser(cfg) if dataset_is_points else DigitDenoiser(cfg)


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
