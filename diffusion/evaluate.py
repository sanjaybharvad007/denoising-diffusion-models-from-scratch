"""Generate from a trained model and score the result."""
from __future__ import annotations

import torch

from diffusion.data import DIGIT_RANGE, NUM_CLASSES, POINT_RANGE, DataConfig, load_digits, sample_points, training_digits
from diffusion.metrics import Classifier, digit_metrics, gaussian_fit_samples, mmd, sliced_wasserstein
from diffusion.process import Diffusion
from diffusion.samplers import sample

EVAL_SEED = 50_000               # generators used for evaluation are never used for training


def balanced_labels(n: int) -> torch.Tensor:
    """``n`` labels cycling through the classes, so every class is equally represented."""
    return torch.arange(n) % NUM_CLASSES


def generate_digits(model, diffusion: Diffusion, n: int, seed: int, steps: int = 50, eta: float = 0.0,
                    guidance: float = 1.0, chunk: int = 500) -> tuple[torch.Tensor, torch.Tensor]:
    """``n`` class-balanced digits and their requested labels. ``steps`` is capped at the model's own step count."""
    steps = min(steps, diffusion.T)
    generator = torch.Generator().manual_seed(seed)
    labels = balanced_labels(n)
    parts = [sample(model, diffusion, (len(y), 1, 8, 8), generator, steps=steps, eta=eta, y=y, guidance=guidance, clip=DIGIT_RANGE)
             for y in labels.split(chunk)]
    return torch.cat(parts), labels


def evaluate_digits(model, diffusion: Diffusion, data: DataConfig, classifier: Classifier, n: int = 1000,
                    seed: int = EVAL_SEED, **sampling) -> dict:
    samples, labels = generate_digits(model, diffusion, n, seed, **sampling)
    train_x, train_y = training_digits(data)
    real = load_digits()
    return digit_metrics(samples, labels, classifier, train_x, train_y, real["test_x"], real["test_y"])


def evaluate_points(model, diffusion: Diffusion, dataset: str, n: int = 4000, seed: int = EVAL_SEED,
                    steps: int | None = None, eta: float = 1.0) -> dict:
    """Distance from generated points to fresh true samples, with a floor and a no-structure baseline.

    Defaults to ancestral sampling over every step, the most faithful sampler for these sharp-edged sets.
    Two distances are reported: sliced Wasserstein (``sw``) and a narrow-kernel MMD (``mmd``), each for
        model     the generated points
        floor     a second, independent set of true samples: the best any generator can score at this n
        gaussian  a Gaussian with the right mean and covariance
    """
    generator = torch.Generator().manual_seed(seed)
    truth, other = sample_points(dataset, n, generator), sample_points(dataset, n, generator)
    sets = {"model": sample(model, diffusion, (n, 2), generator, steps=steps, eta=eta, clip=POINT_RANGE),
            "floor": other, "gaussian": gaussian_fit_samples(other, n, generator)}
    return {"sw": {k: sliced_wasserstein(v, truth) for k, v in sets.items()},
            "mmd": {k: mmd(v, truth) for k, v in sets.items()}}
