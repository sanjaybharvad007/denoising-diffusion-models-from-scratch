"""Every run in the study.

The digit baseline predicts noise (``eps``) under a cosine schedule, samples
from an exponential moving average of its weights, and trains on all 1,438
training digits. Each sweep changes one of those. Point-set runs are a
separate group with their own training budget.
"""
from __future__ import annotations

from dataclasses import replace

from diffusion.data import POINT_SETS, DataConfig
from diffusion.model_defaults import DIGIT_TRAIN, POINT_TRAIN
from diffusion.models import ModelConfig
from diffusion.process import SCHEDULES, TARGETS, DiffusionConfig
from diffusion.train import RunConfig

SEEDS = (0, 1, 2)
FRACTIONS = (0.05, 0.2)                 # besides the full training set
BASELINE = "eps-cosine"


def digit_run(setting: str, seed: int, **changes) -> RunConfig:
    """A digit run that differs from the baseline by ``changes``: {'diffusion': {...}, 'train': {...}, 'data': {...}}."""
    base = RunConfig(f"digits-{setting}-s{seed}", DataConfig("digits", seed=seed), ModelConfig(seed=seed),
                     DiffusionConfig(), replace(DIGIT_TRAIN, seed=seed))
    return replace(base, **{part: replace(getattr(base, part), **values) for part, values in changes.items()})


def point_run(dataset: str, seed: int) -> RunConfig:
    return RunConfig(f"{dataset}-s{seed}", DataConfig(dataset), ModelConfig(seed=seed), DiffusionConfig(),
                     replace(POINT_TRAIN, seed=seed))


def all_runs() -> dict[str, list[RunConfig]]:
    return {
        "targets": [digit_run(f"{target}-{schedule}", s, diffusion={"target": target, "schedule": schedule})
                    for target in TARGETS for schedule in reversed(SCHEDULES) for s in SEEDS],
        "ema": [digit_run("no_ema", s, train={"ema": 0.0}) for s in SEEDS],
        "data_size": [digit_run(f"frac{f}", s, data={"fraction": f}) for f in FRACTIONS for s in SEEDS],
        "points": [point_run(d, s) for d in POINT_SETS for s in SEEDS],
    }


def seeds_of(setting: str) -> list[str]:
    """Run names, one per seed, for a digit setting such as 'eps-cosine', 'no_ema' or 'frac0.05'."""
    return [f"digits-{setting}-s{s}" for s in SEEDS]


def point_seeds(dataset: str) -> list[str]:
    return [f"{dataset}-s{s}" for s in SEEDS]
