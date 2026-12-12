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
