"""The eleven experiments. Each writes its measurements to the store under its own name."""
from __future__ import annotations

import time
from pathlib import Path

import torch

from diffusion.experiments import sampling, training
from diffusion.store import Store

EXPERIMENTS = {
    "reference": training.reference,                # E1
    "targets": training.targets,                    # E2
    "ema": training.ema,                            # E3
    "data_size": training.data_size,                # E4
    "samplers_digits": sampling.samplers_digits,    # E5
    "guidance": sampling.guidance,                  # E6
    "points": training.points,                      # E7
    "samplers_points": sampling.samplers_points,    # E8
    "error_by_noise": sampling.error_by_noise,      # E9
    "samples": sampling.samples,                    # E10
    "loss_curves": training.loss_curves,            # E11
}


def run_experiments(store: Store, runs_dir: Path, only: list[str] | None = None, quiet: bool = False, **overrides) -> list[str]:
    """Run all experiments, or those named. ``overrides`` maps an experiment name to keyword arguments for it."""
    torch.set_num_threads(1)
    unknown = set(only or []) - set(EXPERIMENTS)
    if unknown:
        raise ValueError(f"unknown experiments {sorted(unknown)}; choose from {list(EXPERIMENTS)}")
    names = [n for n in EXPERIMENTS if not only or n in only]
    for name in names:
        started = time.perf_counter()
        EXPERIMENTS[name](store, Path(runs_dir), **overrides.get(name, {}))
        if not quiet:
            print(f"experiment {name} done in {time.perf_counter() - started:.1f}s", flush=True)
    return names
