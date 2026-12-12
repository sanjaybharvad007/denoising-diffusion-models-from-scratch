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
