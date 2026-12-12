"""Measuring generated samples.

Points have a known sampler, so quality is a distance between two sample
sets. Digits are judged by a separate classifier trained on real digits:

    class accuracy    does a sample asked to be a "7" look like a 7 to the classifier?
    Frechet distance  distance between Gaussians fitted to classifier features of real and generated digits
                      (the construction behind FID, with a small in-domain classifier instead of Inception)
    diversity ratio   pixel variation among generated digits of a class, relative to real ones
    close copies      share of samples that sit closer to a training image than held-out real digits usually do
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion.data import NUM_CLASSES, load_digits

CLASSIFIER_SEED = 4321
COPY_QUANTILE = 0.05             # "close" = nearer to the training set than 95% of held-out real digits


# ---------------------------------------------------------------------------- points

def sliced_wasserstein(a: torch.Tensor, b: torch.Tensor, projections: int = 256, seed: int = 0) -> float:
    """Average 1-D Wasserstein-1 distance between two equally sized sample sets over random directions."""
    if a.shape != b.shape:
        raise ValueError("sample sets must have the same shape")
    directions = F.normalize(torch.randn(projections, a.shape[1], generator=torch.Generator().manual_seed(seed)), dim=1)
    pa, pb = (a @ directions.T).sort(dim=0).values, (b @ directions.T).sort(dim=0).values
    return float((pa - pb).abs().mean())


def mmd(a: torch.Tensor, b: torch.Tensor, bandwidth: float = 0.15) -> float:
    """Unbiased squared maximum mean discrepancy with a Gaussian kernel.

    A narrow kernel makes this sensitive to fine structure (a blurred ring
    scores clearly worse than a sharp one), which a sliced Wasserstein
    distance mostly averages away. Can be slightly negative for identical distributions.
    """
    def kernel(x, y):
        return torch.exp(-torch.cdist(x.double(), y.double()) ** 2 / (2 * bandwidth ** 2))

    n, m = len(a), len(b)
    kaa, kbb = kernel(a, a), kernel(b, b)
    within = (kaa.sum() - kaa.trace()) / (n * (n - 1)) + (kbb.sum() - kbb.trace()) / (m * (m - 1))
    return float(within - 2 * kernel(a, b).mean())


def gaussian_fit_samples(reference: torch.Tensor, n: int, generator: torch.Generator) -> torch.Tensor:
    """Samples from the Gaussian with the reference set's mean and covariance: the 'no structure learned' baseline."""
    mean = reference.mean(dim=0)
    chol = torch.linalg.cholesky(torch.cov(reference.T))
    return mean + torch.randn(n, reference.shape[1], generator=generator) @ chol.T


# ---------------------------------------------------------------------------- the judge

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(1, 16, 3, padding=1), nn.Conv2d(16, 32, 3, padding=1)
        self.hidden, self.out = nn.Linear(32 * 4 * 4, 64), nn.Linear(64, NUM_CLASSES)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv2(F.relu(self.conv1(x))))
        return F.relu(self.hidden(F.avg_pool2d(h, 2).flatten(1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.features(x))


def train_classifier(steps: int = 600) -> tuple[Classifier, float]:
    """Train the judge on the real training digits. Returns it with its accuracy on held-out real digits."""
    data = load_digits()
    torch.manual_seed(CLASSIFIER_SEED)
    model = Classifier()
    generator = torch.Generator().manual_seed(CLASSIFIER_SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(steps):
        idx = torch.randint(0, len(data["train_x"]), (128,), generator=generator)
        noisy = data["train_x"][idx] + 0.1 * torch.randn(128, 1, 8, 8, generator=generator)     # mild augmentation
        loss = F.cross_entropy(model(noisy), data["train_y"][idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        accuracy = float((model(data["test_x"]).argmax(1) == data["test_y"]).float().mean())
    return model, accuracy


def load_or_train_classifier(path: Path | str) -> Classifier:
    """The judge, trained once and cached. Training is seeded, so every cache holds the same weights."""
    path = Path(path)
    if not path.exists():
        model, _ = train_classifier()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        torch.save(model.state_dict(), tmp)
        os.replace(tmp, path)                       # atomic, so parallel workers never read a half-written file
    model = Classifier()
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


# ---------------------------------------------------------------------------- digits

def frechet_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Frechet distance between Gaussians fitted to two feature sets ``[N, d]``."""
    a, b = a.double(), b.double()
    mu_a, mu_b = a.mean(0), b.mean(0)
    cov_a, cov_b = torch.cov(a.T), torch.cov(b.T)
    # trace of sqrt(cov_a cov_b) from the eigenvalues of the product, which are real and non-negative in exact arithmetic
    eig = torch.linalg.eigvals(cov_a @ cov_b).real.clamp(min=0)
    return float((mu_a - mu_b).pow(2).sum() + cov_a.trace() + cov_b.trace() - 2 * eig.sqrt().sum())


def nearest_distance(x: torch.Tensor, reference: torch.Tensor, exclude_self: bool = False) -> torch.Tensor:
    """Per sample, Euclidean pixel distance to the closest reference image (and that image's index)."""
    d = torch.cdist(x.flatten(1), reference.flatten(1))
    if exclude_self:
        d.fill_diagonal_(float("inf"))
    return d.min(dim=1)


def class_spread(x: torch.Tensor, y: torch.Tensor) -> float:
    """Mean over classes and pixels of the standard deviation across samples of the class."""
    spreads = [x[y == c].std(dim=0).mean() for c in range(NUM_CLASSES) if (y == c).sum() > 1]
    return float(torch.stack(spreads).mean())


@torch.no_grad()
def digit_metrics(samples: torch.Tensor, labels: torch.Tensor, classifier: Classifier, train_x: torch.Tensor,
                  train_y: torch.Tensor, test_x: torch.Tensor, test_y: torch.Tensor) -> dict:
    """Score generated digits against the training set they came from and against held-out real digits."""
    threshold = torch.quantile(nearest_distance(test_x, train_x).values, COPY_QUANTILE)
    nearest = nearest_distance(samples, train_x).values
    return {
        "class_accuracy": float((classifier(samples).argmax(1) == labels).float().mean()),
        "frechet": frechet_distance(classifier.features(samples), classifier.features(test_x)),
        "diversity_ratio": class_spread(samples, labels) / class_spread(test_x, test_y),
        "close_copies": float((nearest < threshold).float().mean()),
        "nearest_train_median": float(nearest.median()),
    }


@torch.no_grad()
def digit_reference(classifier: Classifier, train_x: torch.Tensor, train_y: torch.Tensor, test_x: torch.Tensor,
                    test_y: torch.Tensor) -> dict:
    """The same metrics for real digits, as the yardstick: what a perfect generator would score.

    The Frechet floor compares two random halves of the real training set of
    the same size as the test set. ``train_as_samples`` is what a generator
    that simply replayed its training set would score.
    """
    half = len(test_x)
    order = torch.randperm(len(train_x), generator=torch.Generator().manual_seed(0))
    a, b = train_x[order[:half]], train_x[order[half: 2 * half]]
    replay = digit_metrics(train_x, train_y, classifier, train_x, train_y, test_x, test_y)
    return {
        "class_accuracy": float((classifier(test_x).argmax(1) == test_y).float().mean()),
        "frechet": frechet_distance(classifier.features(a), classifier.features(test_x)),
        "frechet_train_halves": frechet_distance(classifier.features(a), classifier.features(b)),
        "diversity_ratio": 1.0,
        "close_copies": COPY_QUANTILE,
        "nearest_train_median": float(nearest_distance(test_x, train_x).values.median()),
        "train_as_samples": replay,
    }
