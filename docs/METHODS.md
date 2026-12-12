# Methods

Exact definitions of what is trained and what is measured, with the module that implements each.

## 1. Data (`diffusion/data.py`)

**Point sets.** Four 2-D distributions with exact samplers, all inside [−2, 2]²: two moons, two concentric rings, eight Gaussians on a circle, and a checkerboard of eight squares. Training draws a fresh batch from the sampler at every step, so these models never see the same point twice and cannot memorise.

**Digits.** The 1,797 handwritten digits bundled with scikit-learn, 8×8 pixels, 10 classes, rescaled from [0, 16] to [−1, 1]. One fixed split: 1,438 for training, 359 held out. The held-out digits are never used for training anything; they are the "real data" every metric compares against. Runs on a fraction of the data use a seeded random subset of the training split.

## 2. Forward process (`diffusion/schedules.py`, `diffusion/process.py`)

With `T = 200` steps and a schedule `ᾱ_t` decreasing from about 1 to about 0,

```
x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε,     ε ~ N(0, I)
```

| Schedule | Definition |
|---|---|
| linear | `β_t` linear from 0.0005 to 0.1 (the 0.0001–0.02 of Ho et al. for T = 1000, scaled by 1000/T); `ᾱ_t = Π(1 − β_s)` |
| cosine | `ᾱ_t = f(t)/f(0)`, `f(t) = cos²((t/T + 0.008)/1.008 · π/2)`, `β_t` clipped at 0.999 (Nichol & Dhariwal) |

The cosine schedule removes signal more gradually; halfway through, it retains much more of the input than the linear one.

## 3. Prediction targets (`diffusion/process.py`)

Writing `a = √ᾱ_t`, `s = √(1 − ᾱ_t)`:

| Target | Network is trained to output | Clean sample recovered as |
|---|---|---|
| `eps` | `ε` | `(x_t − s·out)/a` |
| `x0` | `x_0` | `out` |
| `v` | `a·ε − s·x_0` | `a·x_t − s·out` |

Loss: mean squared error between output and target, at one uniformly random step per training example, unweighted. The three are equivalent in what they can represent. They differ in which noise levels a unit of squared error matters most: recovering `x_0` from an `eps` output divides by `a`, which approaches 0 at the noisiest steps.

## 4. Networks (`diffusion/models.py`)

**Points.** An MLP with three hidden layers of 128 units and SiLU activations. Input: the point, sines and cosines of each coordinate at five doubling frequencies, and a 32-dimensional sinusoidal embedding of the step. 40,322 parameters.

**Digits.** A two-level U-Net, 238,337 parameters:

```
stem conv 3×3 → 32 channels
ResBlock(32)  at 8×8      ──────────────── skip ──┐
average-pool to 4×4                               │
ResBlock(64), ResBlock(64)                        │
nearest-neighbour upsample to 8×8, concatenate ◄──┘
ResBlock(96 → 32)
GroupNorm, SiLU, conv 3×3 → 1 channel
```

Each ResBlock is GroupNorm → SiLU → conv → add conditioning → GroupNorm → SiLU → conv, plus a skip. The conditioning vector is the sum of an MLP of the step embedding and a learned embedding of the class label. An eleventh label means "no class".

## 5. Training (`diffusion/train.py`)

| | Digits | Points |
|---|---:|---:|
| Steps | 2,000 | 30,000 |
| Batch | 128 | 512 |
| Optimiser | AdamW, no weight decay | same |
| Learning rate | 0.001, half-cosine decay to 0.0001 | same |
| Gradient clipping | norm 1 | same |
| Label dropout | 10% of labels replaced by "no class" | — |
| Weight average | exponential, decay 0.995, with a short warm-up | same |

Samples are drawn from the averaged weights unless a run turns averaging off.

## 6. Sampling (`diffusion/samplers.py`)

From step `t` to an earlier step `s`, with the network's estimates `x̂_0` and `ε̂`:

```
x_s = √ᾱ_s · x̂_0 + √(1 − ᾱ_s − σ²) · ε̂ + σ·z,        z ~ N(0, I)
σ   = η · √((1 − ᾱ_s)/(1 − ᾱ_t)) · √(1 − ᾱ_t/ᾱ_s)
```

- **η = 1, ancestral** (DDPM): fresh noise at each step. σ² is the variance of the true posterior `q(x_s | x_t, x_0)`.
- **η = 0, DDIM**: no fresh noise; the sample is a deterministic function of the starting noise.
- **Fewer steps**: visit `k` evenly spaced steps from `T − 1` to 0.
- **Clipping**: `x̂_0` is bounded to the data's known range ([−1, 1] for pixels, [−2, 2] for points) and `ε̂` recomputed to stay consistent with `x_t`. Without this, sampling from an `eps` model under the cosine schedule fails at the first step, where `a ≈ 0`.
- **Classifier-free guidance** with scale `w`: `ε̂ = ε̂_uncond + w·(ε̂_cond − ε̂_uncond)`. `w = 0` ignores the label, `w = 1` is the plain conditional model, `w > 1` extrapolates. Two network evaluations per step when `w ∉ {0, 1}`.

## 7. Metrics (`diffusion/metrics.py`)

### Points

Against 4,000 fresh true samples:

- **MMD**: unbiased squared maximum mean discrepancy with a Gaussian kernel of bandwidth 0.15. The narrow kernel makes it sensitive to blurred edges.
- **Sliced Wasserstein**: mean 1-D Wasserstein-1 distance over 256 random projections. Reported for familiarity; it is much less sensitive to fine structure (tested: blurring a ring raises MMD more than eightfold and sliced Wasserstein less than twofold).

Each is reported with a **floor** (a second independent set of true samples: the best achievable at this sample size) and a **Gaussian baseline** (samples from a Gaussian with the data's mean and covariance: what a model that learned no structure would score).

### Digits

A **judge** classifier (two conv layers and a 64-unit hidden layer) is trained once, with a fixed seed, on the real training digits. It scores 97.5% on held-out real digits.

| Metric | Definition | Real digits score |
|---|---|---|
| Judged as requested class | share of samples the judge assigns to the label they were generated for | the judge's own accuracy |
| Fréchet distance | between Gaussians fitted to the judge's 64-d hidden features of the samples and of held-out real digits; the construction behind FID with an in-domain feature extractor | distance from a training subset to the held-out set |
| Diversity ratio | per class, the standard deviation of each pixel across samples, averaged over pixels and classes, divided by the same for held-out real digits | 1 |
| Close copies | share of samples whose nearest training digit (Euclidean, in pixels) is closer than the 5th percentile of the same distance for held-out real digits | 5% by construction |

Run-level scores use 1,000 class-balanced samples from DDIM with 50 steps and guidance 1. The sampler and guidance sweeps use 500.

**What the close-copies number means.** A fresh real digit lands unusually close to some training digit 5% of the time. A generator that produced genuinely new digits from the same distribution would also score about 5%. A generator that replayed its training set would score 100%.

**Caveat on the judge.** The judge was trained on the same real training digits as the generators. It measures "looks like the training distribution to a small classifier", not human-perceived quality.

## 8. Study design (`diffusion/registry.py`)

Digit baseline: `eps` target, cosine schedule, weight averaging, all 1,438 training digits. Three seeds per setting; the seed sets the initial weights, the order of training batches, and (for subsets) which digits are kept.

| Sweep | Settings | Runs |
|---|---|---:|
| targets | 3 targets × 2 schedules (includes the baseline) | 18 |
| ema | weight averaging off | 3 |
| data size | 5% and 20% of the training digits | 6 |
| points | 4 point sets | 12 |
| | | **39** |

The sampler and guidance experiments re-sample from the three trained baseline models; no further training is involved.

## 9. Statistics (`diffusion/stats.py`)

Three seeds per setting. Tables report the mean with the lowest and highest seed. No confidence intervals or significance tests: three points do not support them. Differences smaller than the seed range should be read as not shown.
