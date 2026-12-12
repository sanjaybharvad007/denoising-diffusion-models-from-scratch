"""Generating samples by running the noising process backwards.

One update rule covers both samplers (Song et al., 2021). From step t to an
earlier step s, with the network's estimate of the clean sample ``x0`` and
of the noise ``eps``:

    x_s = sqrt(ab_s) * x0 + sqrt(1 - ab_s - sigma^2) * eps + sigma * z,     z ~ N(0, I)
    sigma = eta * sqrt((1 - ab_s) / (1 - ab_t)) * sqrt(1 - ab_t / ab_s)

``eta = 1`` is ancestral sampling (DDPM): fresh noise at every step.
``eta = 0`` is DDIM: no fresh noise, so the result is a deterministic function of the starting noise.
Using fewer steps than the model was trained with means visiting an evenly spaced subset of them.

Classifier-free guidance (Ho & Salimans, 2022) combines the class-conditional
and unconditional noise estimates as ``uncond + scale * (cond - uncond)``:
scale 0 ignores the label, 1 is the plain conditional model, above 1 pushes
samples further towards what distinguishes the class.
"""
from __future__ import annotations

import torch

from diffusion.process import Diffusion


def step_sequence(T: int, steps: int) -> list[int]:
    """``steps`` evenly spaced step indices from T - 1 down to 0."""
    if not 1 <= steps <= T:
        raise ValueError(f"steps must be between 1 and {T}")
    return sorted({round(i * (T - 1) / max(steps - 1, 1)) for i in range(steps)}, reverse=True) if steps > 1 else [T - 1]


@torch.no_grad()
def predict(model, diffusion: Diffusion, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None,
            guidance: float, clip: float | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Guided estimates ``(x0, eps)`` at step ``t``. ``clip`` bounds the estimated clean sample to ``[-clip, clip]``.

    Clipping matters most at the noisiest steps, where recovering x0 from a
    noise estimate divides by a number close to zero and a small error becomes
    a huge one. The data's known range is free information that stops that.
    """
    if y is None or guidance == 0.0:
        x0, eps = diffusion.to_x0_eps(x, t, model(x, t, None))
    else:
        x0, eps = diffusion.to_x0_eps(x, t, model(x, t, y))
        if guidance != 1.0:
            _, eps_uncond = diffusion.to_x0_eps(x, t, model(x, t, None))
            eps = eps_uncond + guidance * (eps - eps_uncond)
            a, s = diffusion._coef(diffusion.sqrt_ab, t, x), diffusion._coef(diffusion.sqrt_1m_ab, t, x)
            x0 = (x - s * eps) / a
    if clip is not None:
        x0 = x0.clamp(-clip, clip)
        a, s = diffusion._coef(diffusion.sqrt_ab, t, x), diffusion._coef(diffusion.sqrt_1m_ab, t, x)
        eps = (x - a * x0) / s                              # keep x0 and eps consistent with x after clipping
    return x0, eps


@torch.no_grad()
def sample(model, diffusion: Diffusion, shape: tuple[int, ...], generator: torch.Generator, steps: int | None = None,
           eta: float = 0.0, y: torch.Tensor | None = None, guidance: float = 1.0, clip: float | None = None,
           return_trajectory: bool = False):
    """Draw ``shape[0]`` samples. With ``return_trajectory`` also returns ``[steps + 1, *shape]``, noise first."""
    was_training = model.training
    model.eval()
    ab = diffusion.schedule.alpha_bar.float()
    sequence = step_sequence(diffusion.T, steps or diffusion.T)
    x = torch.randn(shape, generator=generator)
    trajectory = [x.clone()]
    for i, t in enumerate(sequence):
        t_batch = torch.full((shape[0],), t, dtype=torch.long)
        x0, eps = predict(model, diffusion, x, t_batch, y, guidance, clip)
        ab_t = ab[t]
        ab_s = ab[sequence[i + 1]] if i + 1 < len(sequence) else torch.tensor(1.0)
        sigma = eta * torch.sqrt((1 - ab_s) / (1 - ab_t)) * torch.sqrt(1 - ab_t / ab_s)
        x = ab_s.sqrt() * x0 + torch.sqrt((1 - ab_s - sigma ** 2).clamp(min=0)) * eps
        if sigma > 0:
            x = x + sigma * torch.randn(shape, generator=generator)
        trajectory.append(x.clone())
    model.train(was_training)
    return (x, torch.stack(trajectory)) if return_trajectory else x
