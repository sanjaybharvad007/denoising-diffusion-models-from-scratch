# Denoising Diffusion Models from Scratch

**An implementation of diffusion models with no diffusion library, and a controlled study of the choices that matter: what the network predicts, how noise is scheduled, how samples are drawn, what guidance trades away, and when a model starts copying its training data.**

Diffusion models generate data by starting from noise and removing a little of it at a time. They are the method behind Imagen, Stable Diffusion and most current image and video generators. This repository builds one from the equations up and studies it at a scale where every experiment can be repeated on a laptop: four 2-D distributions whose true samplers are known, and 1,797 handwritten digits at 8×8 pixels.

![Real and generated digits](results/figures/fig1_digit_samples.png)

| Question | Answer from the experiments |
|---|---|
| Do the samples look like the requested digit? | 96.7% are read as the requested class by a separate classifier that reads real digits correctly 97.5% of the time. |
| How few sampling steps are enough? | 20. Below that, quality falls quickly; above 50, almost nothing changes. |
| Does fresh noise at each step help? | From 20 steps up, yes. At 5 or 10 steps the deterministic sampler is better. |
| What does guidance cost? | At scale 2 every sample is read as its class, and the distance to real data doubles. |
| When does the model copy its training set? | Trained on 71 digits, 98% of samples are near-copies. On 287, 25%. On 1,438, 3%. |

Everything was trained on two CPU cores: 39 training runs in about 40 minutes. Every number below was produced by `python -m diffusion all` and is stored in [`results/`](results/).

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [Background](#2-background)
3. [Setup](#3-setup)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [The library](#9-the-library)
10. [Denoising viewer](#10-denoising-viewer)
11. [Testing](#11-testing)
12. [References](#12-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **The implementation works where it can be checked exactly.** On four 2-D distributions the model's distance to true samples (MMD ×1000) is 0.07–0.23, against 11–77 for a Gaussian with the right mean and covariance. | §4.1 |
| 2 | **Memorisation is a function of data size.** With 71 training digits, 97.6% of samples sit closer to a training digit than real held-out digits normally do. With 1,438 the figure is 2.7%, below the 5% that fresh real digits score. | §4.6 |
| 3 | **A memorising model looks excellent on the wrong metric.** The 71-digit model has the highest class accuracy in the study, 100%. Its distance to real data is three times the baseline's. | §4.6 |
| 4 | **Sampling steps: 20 is the knee.** With the deterministic sampler, Fréchet distance is 21.8 at 5 steps, 13.7 at 20 and 12.8 at 200. | §4.3 |
| 5 | **Which sampler is better depends on the step budget.** Ancestral sampling wins at 20 steps and above on digits, and at 10 and above on point sets. Below that the deterministic sampler wins. | §4.3 |
| 6 | **Few-step samples are less varied, not just blurrier.** At 5 steps, samples are *more* often read as the requested class (99.5%) and show 76% of the real within-class variation. | §4.3 |
| 7 | **Guidance trades variety for recognisability, quickly.** Class accuracy reaches 99.9% at scale 1.5. Fréchet distance rises from 13.1 at scale 1 to 26.6 at scale 2 and 50.3 at scale 5. | §4.4 |
| 8 | **The cosine schedule beats the linear one** for all three prediction targets on Fréchet distance; for two of the three the seed ranges do not overlap. | §4.2 |
| 9 | **The three prediction targets differ less than expected.** Predicting noise gives the most varied samples; predicting the clean image gives the most recognisable and the most near-copies. Fréchet distances overlap. | §4.2 |
| 10 | **Noise prediction is fragile at the last step.** Its error in the recovered image is four times that of the other two targets when the input is pure noise, and sampling fails outright without clipping. | §4.5, §5 |

These are small-scale measurements on tiny images. §6 says what that does and does not support.

---

## 2. Background

**The forward process.** Take a clean sample `x_0` and add Gaussian noise in `T` small steps until nothing of it is left. The amount of signal remaining after step `t` is fixed in advance by a *schedule* `ᾱ_t`, so a noisy sample at any step can be written directly:

```
x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε,     ε ~ N(0, I)
```

**The learned reverse process.** A network sees `x_t` and `t` and is trained, with a plain squared-error loss, to predict something that determines `x_0`: the noise `ε` that was added, the clean sample itself, or a mix of the two called `v`. Generation starts from pure noise and repeatedly uses the network's prediction to step to a slightly less noisy sample.

**Samplers.** The same trained network can be sampled in different ways. *Ancestral* sampling (DDPM) adds fresh noise at every step. *DDIM* adds none, which makes the result a deterministic function of the starting noise and allows large jumps, so far fewer steps than the model was trained with.

**Classifier-free guidance.** Train one network to do both conditional generation ("a 7") and unconditional generation, by dropping the label some of the time. At sampling time, push each step further in the direction that distinguishes the two predictions. This is the main control behind text-to-image quality, and it has a cost that §4.4 measures.

**Memorisation.** A model trained to denoise a finite set of images has an optimal solution that simply reproduces them. Whether a real model generalises or copies is an empirical question about data size and capacity; §4.6 measures it.

---

## 3. Setup

Full definitions are in [`docs/METHODS.md`](docs/METHODS.md).

**Data.**
- *Point sets*: two moons, two rings, eight Gaussians, a checkerboard. Training draws fresh points every step.
- *Digits*: scikit-learn's 8×8 handwritten digits in 10 classes; 1,438 for training, 359 held out as "real data" for every metric.

**Networks.** An MLP with Fourier input features for points (40,322 parameters). A two-level U-Net conditioned on the step and the class label for digits (238,337 parameters).

**Diffusion.** `T = 200` steps. The baseline predicts noise under the cosine schedule.

**Training.** Digits: 2,000 steps at batch 128, about two minutes. Points: 30,000 steps at batch 512, about a minute and a half. Samples come from an exponential moving average of the weights.

**Metrics for digits.** A separate *judge* classifier is trained once on real digits (97.5% accurate on held-out real digits). Generated digits are scored on:

| Metric | Meaning | Real digits score |
|---|---|---:|
| Judged as requested class | does a sample asked to be a 7 read as a 7? | 97.5% |
| Fréchet distance | distance between real and generated digits in the judge's feature space; the construction behind FID | 9.4 |
| Diversity ratio | pixel variation among samples of a class, relative to real digits | 1.00 |
| Close copies | share of samples closer to some training digit than 95% of held-out real digits are | 5% |

A generator that replayed its training set would score 100% on class accuracy, 8.2 on Fréchet distance, 0.99 on diversity and **100% on close copies**. The first three metrics cannot tell it from a perfect model. The fourth exists for that reason.

**Metrics for points.** MMD with a narrow kernel against fresh true samples, with a floor (a second set of true samples) and a baseline (a Gaussian fitted to the data).

**Study design.** Three seeds per setting; tables give the mean with the lowest and highest seed in brackets.

---

## 4. Results

### 4.1 Point sets: checking the implementation against known answers

![True and generated point sets](results/figures/fig2_point_sets.png)

MMD ×1000 to 4,000 fresh true samples, ancestral sampling with all 200 steps:

| Set | Model | Floor (true vs true) | Gaussian fit |
|---|---:|---:|---:|
| Two moons | 0.10 (0.09–0.12) | −0.19 | 32.6 |
| Two rings | 0.18 (0.15–0.20) | −0.15 | 18.9 |
| Eight Gaussians | 0.23 (0.20–0.24) | 0.03 | 77.5 |
| Checkerboard | 0.07 (0.01–0.11) | −0.02 | 11.4 |

The model is 100 to 340 times closer to the data than the no-structure baseline and within a few tenths of the floor. The floor is one draw of an unbiased estimator and can be negative; a model score near it means the two sample sets cannot be told apart at this size.

The bottom row of the figure shows the same models sampled with 10 deterministic steps. The shapes are recognisable and wrong in detail: filaments bridge the two moons, the rings blur into each other, the squares lose their edges. §4.3 quantifies this.

### 4.2 Prediction target and noise schedule

![Targets and schedules](results/figures/fig5_targets.png)

| Network predicts | Schedule | Judged as class, % | Fréchet distance | Diversity ratio | Close copies, % |
|---|---|---:|---:|---:|---:|
| noise | cosine | 96.7 (96.5–96.8) | 11.6 (11.3–12.1) | 0.93 (0.93–0.93) | 2.7 (2.5–2.8) |
| noise | linear | 96.7 (96.3–97.2) | 12.7 (12.3–13.3) | 0.91 (0.90–0.91) | 1.7 (1.5–2.0) |
| velocity | cosine | 98.4 (98.3–98.4) | 12.2 (11.9–12.8) | 0.89 (0.89–0.90) | 3.1 (2.7–3.4) |
| velocity | linear | 98.4 (98.3–98.5) | 13.3 (13.2–13.3) | 0.87 (0.87–0.88) | 2.2 (2.0–2.4) |
| clean image | cosine | 98.7 (98.6–98.8) | 12.9 (12.3–13.7) | 0.87 (0.86–0.87) | 6.1 (5.6–6.5) |
| clean image | linear | 99.0 (98.8–99.1) | 13.5 (13.2–13.9) | 0.83 (0.83–0.84) | 5.3 (4.5–5.9) |

**Schedule.** Cosine gives a lower Fréchet distance than linear for every target. For noise and velocity the seed ranges do not overlap; for clean-image prediction they do.

**Target.** The three sit on a line from "varied" to "recognisable". Noise prediction has the highest diversity (0.93) and the lowest class accuracy (96.7%, just under the 97.5% of real digits). Clean-image prediction has the lowest diversity (0.83–0.87), the highest class accuracy (99%), and about twice as many close copies. Velocity is in between on every column. Samples that are read as their class *more* often than real digits are is not a sign of higher quality: real handwriting includes ambiguous digits, and a model that never produces one is missing part of the distribution.

On Fréchet distance, noise prediction under the cosine schedule is best on average, and its range overlaps with velocity's. This study does not separate them.

### 4.3 Sampling: how many steps, and which sampler

![Sampler comparison](results/figures/fig3_samplers.png)

Baseline digit models, 500 samples per setting:

| Steps | DDIM: Fréchet | DDIM: diversity | Ancestral: Fréchet | Ancestral: diversity |
|---:|---:|---:|---:|---:|
| 5 | 21.8 (21.4–22.2) | 0.76 | 28.0 (26.7–29.0) | 0.62 |
| 10 | 15.5 (15.4–15.7) | 0.85 | 20.2 (19.8–20.5) | 0.74 |
| 20 | 13.7 (13.4–13.9) | 0.90 | 13.1 (12.6–13.3) | 0.82 |
| 50 | 13.1 (12.6–13.3) | 0.93 | 11.2 (10.9–11.4) | 0.86 |
| 100 | 12.9 (12.4–13.2) | 0.94 | 10.3 (9.9–10.6) | 0.86 |
| 200 | 12.8 (12.3–13.1) | 0.94 | 10.8 (10.7–10.9) | 0.87 |

**Diminishing returns set in at 20 steps.** For DDIM, going from 5 to 20 steps improves Fréchet distance by 8.1; going from 20 to 200 improves it by 0.9. A tenfold saving in compute costs very little.

**The two samplers cross.** At 5 and 10 steps DDIM is clearly better. From 20 steps up, ancestral sampling is better, and at 100 steps its Fréchet distance of 10.3 is within one point of what real digits score (9.4). The usual explanation is that fresh noise lets later steps correct errors made by earlier ones, which helps when there are enough later steps and hurts when there are not.

**Ancestral samples are less varied at every step count** (0.87 against 0.94 at 200 steps) and are read as their class more often (98.3% against 96.9%). Ancestral sampling's better Fréchet distance does not come from covering the data more widely.

**Too few steps reduces variety.** At 5 steps both samplers produce digits that the judge reads as the requested class more than 99% of the time, with 62–76% of the real variation. The samples collapse towards a typical digit of each class.

**The point sets agree, more sharply.** Mean MMD ×1000 over the four sets:

| Steps | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|---:|---:|
| DDIM | 24.7 | 5.7 | 2.5 | 0.88 | 0.52 | 0.41 |
| Ancestral | 29.4 | 3.6 | 1.1 | 0.35 | 0.08 | 0.01 |

Ancestral sampling keeps improving to the floor. DDIM levels off around 0.4 even with all 200 steps: on distributions with sharp edges, the deterministic sampler leaves a residual error that more steps do not remove. Per-set numbers are in [`results/tables.md`](results/tables.md).

### 4.4 Classifier-free guidance

![Guidance sweep](results/figures/fig4_guidance.png)

| Scale | Judged as class, % | Fréchet distance | Diversity ratio | Close copies, % |
|---:|---:|---:|---:|---:|
| 0 (label ignored) | 12.0 (11.8–12.2) | 31.7 (30.4–33.5) | 1.29 | 0.1 |
| 1 (plain conditional) | 97.3 (97.0–97.6) | 13.1 (12.6–13.3) | 0.93 | 1.7 |
| 1.5 | 99.9 (99.8–100) | 18.0 (17.7–18.1) | 0.85 | 5.0 |
| 2 | 100 (100–100) | 26.6 (25.7–27.7) | 0.81 | 6.7 |
| 3 | 100 (100–100) | 39.1 (37.4–42.0) | 0.79 | 6.5 |
| 5 | 100 (100–100) | 50.3 (46.7–56.6) | 0.81 | 4.8 |

At scale 0 the label is ignored and class accuracy is at chance, as it should be. Scale 1 is the best on Fréchet distance. Everything above it buys class accuracy that was already near its ceiling, and pays with distance to the real distribution: double at scale 2, nearly four times at scale 5.

This looks different from the usual picture in large text-to-image models, where moderate guidance improves FID. The plain conditional model here already matches its condition 97% of the time, so there is little for guidance to fix. In a model where the unguided samples often ignore the prompt, the same mechanism has something to gain. What this experiment does show is the cost side: every increase in scale reduced variety or moved samples away from real data.

The right-hand panel of the figure at the top of this page shows scale 3: clean, bold, and more alike.

### 4.5 Where each prediction target is accurate

All three targets can be converted to an estimate of the clean image. Scoring that estimate on held-out digits at each noise level puts them in one unit.

![Error in the recovered image by noise level](results/figures/fig7_error_by_noise.png)

| Noise share of the input | Noise prediction | Clean-image prediction | Velocity prediction |
|---:|---:|---:|---:|
| 0% | 0.0001 | 0.0033 | 0.0001 |
| 26% | 0.052 | 0.052 | 0.051 |
| 76% | 0.130 | 0.124 | 0.125 |
| 97% | 0.197 | 0.168 | 0.168 |
| 100% | 0.756 (0.712–0.807) | 0.179 | 0.183 |

Across the middle of the range the three are within a few percent of each other. They differ at the ends, in the way the algebra predicts:

- **Nearly clean input.** Clean-image prediction is more than 20 times worse (0.0033 against about 0.0001). The input already *is* the answer; a network predicting noise only has to output something small, while one predicting the image has to reproduce its input through a U-Net.
- **Pure noise.** Noise prediction is four times worse. Recovering the image from a noise estimate divides by `√ᾱ_t`, which is close to zero here, so any error is amplified.
- **Velocity** matches the better of the two at both ends, which is what it was designed for.

### 4.6 Memorisation

The same model and training recipe, on 71, 287 and all 1,438 training digits.

![Memorisation against training-set size](results/figures/fig6_memorisation.png)

| Training digits | Close copies, % | Median distance to nearest training digit | Judged as class, % | Fréchet distance | Diversity ratio | Final training loss |
|---:|---:|---:|---:|---:|---:|---:|
| 71 | 97.6 (96.4–98.3) | 0.79 | 100 (100–100) | 38.0 (34.4–42.4) | 0.73 | 0.044 |
| 287 | 24.8 (23.2–27.5) | 2.02 | 98.8 (98.2–99.1) | 15.9 (13.8–18.2) | 0.85 | 0.102 |
| 1,438 | 2.7 (2.5–2.8) | 2.18 | 96.7 (96.5–96.8) | 11.6 (11.3–12.1) | 0.93 | 0.128 |
| *real held-out digits* | *5.0* | *2.12* | *97.5* | *9.4* | *1.00* | |

**With 71 digits the model reproduces its training set.** The figure shows ten generated digits above the closest training digit to each: they are the same images with slight noise. A median distance of 0.79 compares with 2.12 for real held-out digits.

**With 1,438 it does not.** 2.7% close copies is below the 5% that fresh real digits score, and the median distance to the training set (2.18) is slightly larger than for real digits. The right-hand pairs in the figure are the same digit class in a similar style, and visibly different images.

**The transition is gradual.** At 287 digits a quarter of samples are near-copies.

**Three of the five columns reward the memorising model.** It has the best class accuracy and the lowest training loss in the study. Only the copy metric and the Fréchet distance to *held-out* data expose it, and the Fréchet distance does so only because the 71 digits cover the distribution poorly. A model that memorised a large training set would pass that too (§3: replaying all 1,438 training digits scores 8.2). Measuring distance to the training set directly is the only check here that would always catch it.

### 4.7 Weight averaging

| Sampling weights | Judged as class, % | Fréchet distance | Diversity ratio |
|---|---:|---:|---:|
| Moving average | 96.7 (96.5–96.8) | 11.6 (11.3–12.1) | 0.93 |
| Raw | 96.7 (96.4–97.0) | 13.6 (12.1–15.7) | 0.92 |

Same training runs, different weights at sampling time. Averaging lowers the Fréchet distance by 2.0 on average and narrows the spread across seeds from 3.6 to 0.8. The ranges touch at 12.1, so with three seeds this is suggestive only. Class accuracy and diversity are unchanged.

---

## 5. What did not work

The full log is in [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).

- **The first point-set model was far worse than a Gaussian blob.** Sampling diverged: with noise prediction under the cosine schedule, the first sampling step divides by a number near zero. Bounding the estimated clean sample to the data's known range fixed it. §4.5 later measured the cause.
- **After that fix the model was still no better than the Gaussian baseline** (MMD ×1000 of 22 against 18 on the rings). An MLP fed raw coordinates learns smooth functions first; thin rings and square edges need sharp ones. Adding sines and cosines of the input at five frequencies, a larger batch, and ten times more steps brought it to 0.18.
- **The first quality metric could not see the problem.** Sliced Wasserstein distance scored a blob at 65 and the true distribution at 15, a ratio of four, and barely penalised blurred rings. A narrow-kernel MMD separates the final model from the blob by a factor of about 100. Both are reported; conclusions use MMD.
- **Evaluating point sets with 50 deterministic steps** made a well-trained model look mediocre. The model was fine; the sampler was the bottleneck (§4.3). Point-set evaluation now uses ancestral sampling with all steps.
- **Guidance was expected to improve Fréchet distance at moderate scales**, as it does in large text-to-image models. It did not at any scale above 1 (§4.4).
- **Predicting noise was expected to be clearly best**, as the standard choice. It is best on one metric by a margin inside the seed range (§4.2).

---

## 6. Limitations

- **Tiny images.** 8×8 greyscale digits are far from the regime diffusion models are used in. Findings about architecture, schedules and guidance at this scale are a demonstration of mechanisms, not a prediction about large models. The guidance result in particular is known to differ at scale (§4.4).
- **Three seeds per setting.** Tables show the range. No significance tests. Several comparisons (§4.2 targets, §4.7 averaging) are inside or at the edge of the seed range and are described that way.
- **The judge is small and in-domain.** Class accuracy and Fréchet distance come from a classifier trained on the same 1,438 digits as the generators. They measure agreement with that classifier's view of the data. No human evaluation was done.
- **Fréchet distance on few samples is biased and noisy.** Run-level scores use 1,000 samples against 359 held-out digits; the sweeps use 500. Two random halves of the real training set score 13.8 against each other while a training subset scores 9.4 against the held-out set, which shows how much the estimate moves. Comparisons are made only within an experiment, at equal sample counts.
- **"Close copies" depends on a distance and a threshold.** Euclidean distance in pixel space, with a threshold set at the 5th percentile for real data. On larger images pixel distance is a poor measure of similarity.
- **Short training.** 2,000 steps for digits. Longer training could change the ranking of targets and would be expected to increase memorisation at small data sizes.
- **One architecture and one `T`.** No sweep over model size, which is the other half of the memorisation question, and no test of other step counts in training.
- **Uniform loss weighting only.** Much of the practical difference between prediction targets comes from how the loss is weighted across noise levels; that was not varied.
- **Samplers.** Only first-order DDIM and ancestral sampling. No higher-order solvers, which are what make very few steps work in practice.

---

## 7. Reproducing

Requirements: Python 3.10 or later, PyTorch, scikit-learn (for the digits), matplotlib, pytest. No GPU, no downloads.

```bash
pip install -r requirements.txt

python -m diffusion all        # train 39 runs, run 11 experiments, write figures and tables
python -m diffusion list       # score of every run
```

`all` takes under an hour on two cores: 73 CPU-minutes of training and about 13 minutes of analysis. Each stage can be run alone and training is cached per run:

```bash
python -m diffusion train --only points         # one sweep
python -m diffusion analyze --only guidance     # one experiment
python -m diffusion report                      # figures, tables.md, summary.json, viewer data
```

**Generating digits without training anything.** The seed-0 baseline model is committed under `results/models/`:

```bash
python scripts/generate.py --digit 7 --count 5 --guidance 2 --steps 20
```

```
5 samples of the digit 7: 20 steps, guidance 2, eta 0

    ::%%@@@@++         ##@@%%@@--         ..%%@@@@@@..       --%%@@@@%%--       ..**##%%@@**
    %%%%**@@++         ++++==@@::         ++**==##%%         ##%%**%%##         **%%**##@@**
    --  ::@@::             ++%%--         ..    %%==         ==....@@::         **::  **##
      ::##@@==         ..##@@@@**           ..++@@--           ..**##           --  ..%%::
    **@@@@@@++         ##@@**::           **@@@@@@++         **@@@@@@==           ::####..
  ..++%%%%==           ::@@--             --**@@..           --@@##==..           **@@++..
    ..@@==             ==%%                 ##**             ..%%--               ****
    ==@@               @@--               ::@@::             ++##                 ##::

the judge classifier reads them as: 7 7 7 7 7  (5 of 5 as requested)
```

**Expect small differences if you retrain.** Runs are seeded and single-threaded, which makes them repeatable on one machine. Across machines and PyTorch versions low-order bits differ and scores move slightly; see [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

**Docker.** `docker build -t diffusion . && docker run --rm -v "$PWD/results:/work/results" diffusion`. The Dockerfile has not been built; the environment this was developed in has no Docker daemon.

---

## 8. Repository layout

```
diffusion/
  data.py              four 2-D point sets; digits with a fixed train/held-out split
  schedules.py         linear and cosine noise schedules
  process.py           forward noising; eps, x0 and v targets and conversions between them
  models.py            MLP with Fourier features; U-Net with step and class conditioning
  samplers.py          one update rule for DDIM and ancestral sampling; guidance; clipping
  train.py             training loop, weight averaging, run configs, saving and loading
  metrics.py           MMD, sliced Wasserstein, judge classifier, Fréchet distance, copy detection
  evaluate.py          generate and score
  model_defaults.py    training budgets for digits and points
  registry.py          the 39 runs
  runner.py            parallel, cached execution
  store.py             SQLite store for runs and measurements
  stats.py             summaries over seeds
  experiments/         the eleven experiments, E1–E11
  report/              figures, tables, viewer export
  cli.py               python -m diffusion {train,analyze,report,all,list}
tests/                 72 tests
scripts/
  generate.py          sample digits from the shipped model, in the terminal
viewer/                TypeScript page for scrubbing from noise to sample
results/
  figures/             the seven figures in this README
  tables.md            every table, generated
  summary.json         every measurement, machine-readable
  results.sqlite       the same plus sample images, queryable
  models/              baseline digit model, one point-set model, the judge
docs/
  METHODS.md           exact definitions
  EXPERIMENT_LOG.md    what was tried, in order
  REPRODUCING.md       timings, determinism, how to extend
```

---

## 9. The library

**Noise a sample and recover it.**

```python
import torch
from diffusion.process import Diffusion, DiffusionConfig

d = Diffusion(DiffusionConfig(T=200, schedule="cosine", target="v"))
x0, eps = torch.randn(4, 1, 8, 8), torch.randn(4, 1, 8, 8)
t = torch.tensor([10, 50, 120, 199])
x_t = d.q_sample(x0, t, eps)
x0_hat, eps_hat = d.to_x0_eps(x_t, t, d.target(x0, t, eps))     # exact when given the true target
```

**Train a model.**

```python
from diffusion.data import DataConfig
from diffusion.train import RunConfig, TrainConfig, train

result = train(RunConfig("demo", DataConfig("rings"), train=TrainConfig(steps=3000, batch=512, label_dropout=0.0)))
result["scores"]["mmd"]        # model, floor and Gaussian baseline
```

**Sample from a trained model, any way you like.**

```python
from diffusion.samplers import sample
from diffusion.train import load

model, diffusion, _ = load("results/models/digits")
sevens = sample(model, diffusion, (16, 1, 8, 8), torch.Generator().manual_seed(0),
                steps=20, eta=0.0, y=torch.full((16,), 7), guidance=1.5, clip=1.0)
```

`steps` is how many of the 200 training steps to visit, `eta` moves between DDIM (0) and ancestral (1), `guidance` is the classifier-free scale.

**Query results.**

```python
from diffusion.store import Store

store = Store("results/results.sqlite")
store.get("guidance", "digits")
store.query("SELECT name FROM runs WHERE sweep = 'data_size'")
```

**Design decisions:**

- *One sampler function.* DDIM and ancestral sampling are the same update with a different `eta`, so they cannot drift apart in implementation.
- *Targets are a property of the process, not the sampler.* Every sampler works in terms of the implied clean sample and noise, so adding a target touches one file.
- *A sampler test with a perfect denoiser.* A stand-in network that knows the data is a single point must make every sampler, target and step count land on that point. This catches sign and indexing errors that would otherwise only show up as slightly worse samples.
- *Metrics come with yardsticks.* Every score is stored next to what real data scores and what a trivial baseline scores.
- *Experiments write to a store; figures only read from it.*
- *Cached training refuses stale configs.*

---

## 10. Denoising viewer

A single page with one slider that runs from pure noise to the finished sample. It shows ten digits, one per class, or a cloud of 400 points beside true samples.

```bash
make viewer        # builds, copies results/viewer_data.json, serves on http://localhost:8000
```

Written in TypeScript with no runtime dependencies. The page computes only layout and two progress read-outs; its pure functions are tested under Node.

---

## 11. Testing

```bash
make test           # 72 Python tests, about a minute and a half
make viewer-test    # 7 TypeScript tests
make lint           # pyflakes
```

What the tests pin down:

- **Process**: noised samples have the scheduled mean and variance; for all three targets, the true target converts back to the exact clean sample and noise; schedules decrease monotonically from clean to noise.
- **Samplers**: with a perfect denoiser every sampler lands on the data for every target at 3, 20 and 100 steps; DDIM is deterministic given the noise; guidance at scale 0 equals the unconditional prediction and scales linearly; clipped estimates still explain the input exactly.
- **Metrics**: Fréchet distance matches closed forms for a mean shift and a scaling; MMD sees a blur that sliced Wasserstein nearly misses; real held-out digits score 5% close copies and the training set scores 100%; uniform noise scores below 30% class accuracy.
- **Training**: same seed, same history; the loss of a perfect denoiser is zero; a small point model beats the Gaussian baseline; a saved run reloads to the same score.
- **Pipeline**: all 39 runs in miniature, all eleven experiments, the report.
- **Shipped results**: the committed models reproduce their stored scores, the committed judge equals a freshly trained one, and every figure appears in this README.

Continuous integration (`.github/workflows/ci.yml`) runs lint and both suites on every push.

---

## 12. References

- Sohl-Dickstein, Weiss, Maheswaranathan, Ganguli. *Deep Unsupervised Learning using Nonequilibrium Thermodynamics.* ICML 2015. [arXiv:1503.03585](https://arxiv.org/abs/1503.03585)
- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models.* ICML 2021. [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
- Ho, Salimans. *Classifier-Free Diffusion Guidance.* 2022. [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)
- Salimans, Ho. *Progressive Distillation for Fast Sampling of Diffusion Models.* ICLR 2022. [arXiv:2202.00512](https://arxiv.org/abs/2202.00512)
- Saharia et al. *Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding* (Imagen). NeurIPS 2022. [arXiv:2205.11487](https://arxiv.org/abs/2205.11487)
- Carlini et al. *Extracting Training Data from Diffusion Models.* USENIX Security 2023. [arXiv:2301.13188](https://arxiv.org/abs/2301.13188)
- Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium* (FID). NeurIPS 2017. [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)

## Licence

MIT. See [LICENSE](LICENSE).
