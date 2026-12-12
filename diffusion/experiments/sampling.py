"""Experiments that load trained models and sample from them in new ways."""
from __future__ import annotations

from pathlib import Path

import torch

from diffusion.data import DIGIT_RANGE, NUM_CLASSES, POINT_RANGE, POINT_SETS, DataConfig, load_digits, sample_points, training_digits
from diffusion.evaluate import EVAL_SEED, balanced_labels, evaluate_digits, evaluate_points, generate_digits
from diffusion.experiments.common import baseline_models, judge, summarise_dicts
from diffusion.metrics import nearest_distance
from diffusion.process import TARGETS
from diffusion.registry import point_seeds
from diffusion.samplers import predict, sample
from diffusion.stats import summarise
from diffusion.store import Store
from diffusion.train import load

SEED = EVAL_SEED + 1000
STEP_COUNTS = (5, 10, 20, 50, 100, 200)
SAMPLERS = {"ddim": 0.0, "ancestral": 1.0}
GUIDANCE = (0.0, 1.0, 1.5, 2.0, 3.0, 5.0)


def samplers_digits(store: Store, runs_dir: Path, step_counts=STEP_COUNTS, n: int = 500) -> None:
    """E5. How few sampling steps are enough, and does fresh noise at each step help?"""
    models, classifier = baseline_models(store, runs_dir), judge(runs_dir)
    for name, eta in SAMPLERS.items():
        rows = []
        for steps in step_counts:
            scores = [evaluate_digits(m, d, DataConfig(**r["config"]["data"]), classifier, n=n, seed=SEED, steps=steps, eta=eta)
                      for m, d, r in models]
            rows.append({"steps": steps, **summarise_dicts(scores)})
        store.put("samplers_digits", name, rows)


def samplers_points(store: Store, runs_dir: Path, step_counts=STEP_COUNTS, n: int = 4000) -> None:
    """E8. The same question on point sets, where the answer can be measured exactly."""
    for dataset in POINT_SETS:
        models = [load(Path(runs_dir) / name)[:2] for name in point_seeds(dataset)]
        out = {}
        for name, eta in SAMPLERS.items():
            out[name] = [{"steps": steps, "mmd": summarise([evaluate_points(m, d, dataset, n=n, seed=SEED, steps=steps, eta=eta)
                                                            ["mmd"]["model"] for m, d in models])} for steps in step_counts]
        store.put("samplers_points", dataset, out)


def guidance(store: Store, runs_dir: Path, scales=GUIDANCE, n: int = 500, steps: int = 50) -> None:
    """E6. What classifier-free guidance buys and what it costs."""
    models, classifier = baseline_models(store, runs_dir), judge(runs_dir)
    rows = []
    for scale in scales:
        scores = [evaluate_digits(m, d, DataConfig(**r["config"]["data"]), classifier, n=n, seed=SEED, steps=steps, guidance=scale)
                  for m, d, r in models]
        rows.append({"scale": scale, **summarise_dicts(scores)})
    store.put("guidance", "digits", rows)
