"""Denoising diffusion models, written from scratch.

Layout:
    data        2-D toy distributions and 8x8 handwritten digits
    schedules   how much noise is added at each step
    process     the forward (noising) process and the three prediction targets
    models      denoisers: an MLP for points, a small U-Net for images
    samplers    ancestral (DDPM) and deterministic (DDIM) sampling, with classifier-free guidance
    train       training loop with an exponential moving average of the weights
    metrics     sample quality, class fidelity, diversity and memorisation
"""
__version__ = "1.0.0"
