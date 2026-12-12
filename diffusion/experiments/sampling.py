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


@torch.no_grad()
def error_by_noise(store: Store, runs_dir: Path, levels: int = 10) -> None:
    """E9. How well each target recovers the clean digit, by how noisy the input is.

    All three targets are converted to an estimate of the clean image (bounded
    to the pixel range) and scored by squared error on held-out digits, so the
    comparison is in one common unit.
    """
    test = load_digits()
    x0, y = test["test_x"], test["test_y"]
    noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(SEED))
    for target in TARGETS:
        models = baseline_models(store, runs_dir, f"{target}-cosine")
        T = models[0][1].T
        steps = [round(i * (T - 1) / (levels - 1)) for i in range(levels)]
        errors = []
        for t in steps:
            tb = torch.full((len(x0),), t, dtype=torch.long)
            errors.append(summarise([float(((predict(m, d, d.q_sample(x0, tb, noise), tb, y, 1.0, DIGIT_RANGE)[0] - x0) ** 2).mean())
                                     for m, d, _ in models]))
        store.put("error_by_noise", target, {"step": steps, "signal_share": [float(models[0][1].schedule.alpha_bar[t]) for t in steps],
                                             "x0_error": errors})


def _round(t: torch.Tensor, digits: int = 3) -> list:
    return (t * 10 ** digits).round().div(10 ** digits).tolist()


@torch.no_grad()
def samples(store: Store, runs_dir: Path, per_class: int = 4, points_n: int = 1500, frames: int = 20) -> None:
    """E10. Pictures: sample grids, nearest training images, point clouds and denoising trajectories."""
    model, diffusion, result = baseline_models(store, runs_dir)[0]
    real = load_digits()
    n = per_class * NUM_CLASSES
    grids = {"real": _round(torch.stack([real["test_x"][real["test_y"] == c][:per_class] for c in range(NUM_CLASSES)], 1).flatten(0, 1))}
    for scale in (1.0, 3.0):
        grids[f"guidance_{scale:g}"] = _round(generate_digits(model, diffusion, n, SEED, guidance=scale)[0])
    store.put("samples", "digit_grids", {"per_class": per_class, "labels": balanced_labels(n).tolist(), **grids})

    pairs = {}
    for setting in ("frac0.05", "eps-cosine"):                       # smallest training set against the full one
        m, d, r = baseline_models(store, runs_dir, setting)[0]
        train_x, _ = training_digits(DataConfig(**r["config"]["data"]))
        generated, labels = generate_digits(m, d, NUM_CLASSES, SEED + 1)
        distance, index = nearest_distance(generated, train_x)
        pairs[setting] = {"train_size": len(train_x), "generated": _round(generated), "nearest": _round(train_x[index]),
                          "distance": _round(distance), "labels": labels.tolist()}
    store.put("samples", "nearest_pairs", pairs)

    y = torch.arange(NUM_CLASSES)
    _, trajectory = sample(model, diffusion, (NUM_CLASSES, 1, 8, 8), torch.Generator().manual_seed(SEED + 2), steps=min(frames, diffusion.T), y=y,
                           clip=DIGIT_RANGE, return_trajectory=True)
    store.put("samples", "digit_trajectory", {"labels": y.tolist(), "frames": _round(trajectory.clamp(-2, 2).flatten(2), 2)})

    clouds = {}
    for dataset in POINT_SETS:
        m, d = load(Path(runs_dir) / point_seeds(dataset)[0])[:2]
        generator = torch.Generator().manual_seed(SEED + 3)
        truth = sample_points(dataset, points_n, generator)
        final, trajectory = sample(m, d, (points_n, 2), generator, eta=1.0, clip=POINT_RANGE, return_trajectory=True)
        few = sample(m, d, (points_n, 2), generator, steps=min(10, d.T), eta=0.0, clip=POINT_RANGE)
        keep = [round(i * d.T / frames) for i in range(frames + 1)]
        clouds[dataset] = {"true": _round(truth), "generated": _round(final), "ddim10": _round(few),
                           "trajectory": _round(trajectory[keep][:, :400].clamp(-3, 3), 2)}
    store.put("samples", "point_clouds", clouds)
