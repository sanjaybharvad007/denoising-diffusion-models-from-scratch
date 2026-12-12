"""Datasets small enough to study diffusion on a CPU.

Two kinds:
    points  four 2-D distributions with known samplers, so sample quality can be measured exactly
    digits  1,797 handwritten digits at 8x8 pixels (bundled with scikit-learn), scaled to [-1, 1]
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

POINT_SETS = ("moons", "rings", "gaussians", "checkerboard")
NUM_CLASSES = 10
POINT_RANGE = 2.0                # every point set lies inside [-2, 2]^2
DIGIT_RANGE = 1.0                # pixels lie in [-1, 1]
DIGIT_TEST_FRACTION = 0.2
DIGIT_SPLIT_SEED = 1234          # the train/test split never changes between runs


@dataclass(frozen=True)
class DataConfig:
    dataset: str = "digits"
    fraction: float = 1.0        # share of the digit training set to use (ignored for points)
    seed: int = 0                # which subset, when fraction < 1

    def __post_init__(self):
        if self.dataset != "digits" and self.dataset not in POINT_SETS:
            raise ValueError(f"unknown dataset {self.dataset!r}; choose 'digits' or one of {POINT_SETS}")
        if not 0.0 < self.fraction <= 1.0:
            raise ValueError("fraction must be in (0, 1]")

    @property
    def is_points(self) -> bool:
        return self.dataset in POINT_SETS


def sample_points(name: str, n: int, generator: torch.Generator) -> torch.Tensor:
    """``[n, 2]`` samples, roughly inside [-1.5, 1.5]^2."""
    def rand(*shape):
        return torch.rand(*shape, generator=generator)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    if name == "moons":
        upper = rand(n) < 0.5
        angle = rand(n) * math.pi
        x = torch.where(upper, torch.cos(angle), 1 - torch.cos(angle)) - 0.5
        y = torch.where(upper, torch.sin(angle), 0.5 - torch.sin(angle)) - 0.25
        return torch.stack([x, y], dim=1) + 0.05 * randn(n, 2)
    if name == "rings":
        radius = torch.where(rand(n) < 0.5, torch.tensor(0.5), torch.tensor(1.2))
        angle = rand(n) * 2 * math.pi
        return torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], dim=1) + 0.04 * randn(n, 2)
    if name == "gaussians":
        k = torch.randint(0, 8, (n,), generator=generator)
        centres = torch.stack([torch.cos(k * math.pi / 4), torch.sin(k * math.pi / 4)], dim=1) * 1.1
        return centres + 0.07 * randn(n, 2)
    if name == "checkerboard":
        col = torch.randint(0, 4, (n,), generator=generator)
        row = torch.randint(0, 2, (n,), generator=generator) * 2 + col % 2      # only cells where row + col is even
        return (torch.stack([col, row], dim=1) + rand(n, 2)) * 0.75 - 1.5
    raise ValueError(f"unknown point set {name!r}")


def load_digits() -> dict[str, torch.Tensor]:
    """All digits, split once into train and test.

    Returns ``train_x [N, 1, 8, 8]``, ``train_y [N]``, ``test_x``, ``test_y``; pixels in [-1, 1].
    """
    from sklearn.datasets import load_digits as sk_load

    raw = sk_load()
    x = torch.tensor(raw.images, dtype=torch.float32).unsqueeze(1) / 8.0 - 1.0
    y = torch.tensor(raw.target, dtype=torch.long)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(DIGIT_SPLIT_SEED))
    n_test = int(len(x) * DIGIT_TEST_FRACTION)
    test, train = order[:n_test], order[n_test:]
    return {"train_x": x[train], "train_y": y[train], "test_x": x[test], "test_y": y[test]}


def training_digits(cfg: DataConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """The digit training set, or a seeded subset of it."""
    d = load_digits()
    x, y = d["train_x"], d["train_y"]
    if cfg.fraction < 1.0:
        keep = torch.randperm(len(x), generator=torch.Generator().manual_seed(cfg.seed))[: max(NUM_CLASSES, int(len(x) * cfg.fraction))]
        x, y = x[keep], y[keep]
    return x, y
