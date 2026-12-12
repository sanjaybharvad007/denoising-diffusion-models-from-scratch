# Experiment log

What was tried, in order, including what failed. The README reports the final state; this file reports how it got there.

## 1. First end-to-end run

Digits worked at the first attempt: 1,500 training steps gave 94.9% class accuracy and a Fréchet distance of 11.3 against a real-data value of 9.4.

Points did not. Two moons, 2,000 steps, DDIM with 50 steps:

| | Sliced Wasserstein to true samples |
|---|---:|
| Model | 1.21 |
| Gaussian fit | 0.12 |
| Floor | 0.04 |

Ten times worse than a blob means the sampler was diverging, not that the model was weak.

## 2. Divergence at the first sampling step

Cause: with noise prediction, the clean sample is recovered as `(x_t − s·ε̂)/a`. Under the cosine schedule `a = √ᾱ_t` is about 0.005 at the last step, so an error of 0.01 in `ε̂` becomes an error of 2 in `x̂_0`. Digits had been protected by clipping `x̂_0` to [−1, 1]; points had no clipping.

Fix: bound `x̂_0` to the data's known range for points as well ([−2, 2]) and recompute `ε̂` to stay consistent. After the fix the moons scored 0.086 (floor 0.044, Gaussian 0.125).

Experiment E9 was added later to measure this directly: at the last step, the noise-prediction model's error in the recovered digit is 0.76 against 0.18 for the other two targets.

## 3. Still not learning structure

With clipping, all four sets scored between the floor and the Gaussian baseline, closer to the baseline. On the rings, only 34% of generated points lay near either ring (true samples: 99.8%). Changing schedule, target and sampler made no difference:

| Schedule | Target | Share of points near a ring |
|---|---|---:|
| cosine | eps | 33.6% |
| linear | eps | 33.6% |
| cosine | x0 | 26.5% |
| cosine | v | 33.7% |

So the problem was the network or its training, not the diffusion machinery.

| Change | MMD ×1000 on rings (Gaussian baseline 17.6) |
|---|---:|
| Raw coordinates, 4,000 steps, batch 128 | 22.1 |
| Raw coordinates, 6,000 steps, batch 512 | 17.4 |
| Fourier features, 4,000 steps, batch 128 | 12.1 |
| Fourier features, 6,000 steps, batch 512 | 2.1 |
| Fourier features, 15,000 steps, batch 512, learning-rate decay | 0.9 |

Fourier features of the input coordinates were the decisive change; more data per step and more steps did the rest. Results between repeated short runs varied a lot (one 6,000-step run with decay scored 10.2), which is why the final budget is 30,000 steps.

## 4. The metric was hiding the problem

Sliced Wasserstein put the Gaussian blob at 0.065 and true-versus-true at 0.015 on the rings. A model at 0.05 looked "most of the way there" while visibly producing a blob. MMD with a 0.15 bandwidth was added. A test now checks that blurring a ring raises MMD more than eightfold and sliced Wasserstein less than twofold.

## 5. The sampler was the last bottleneck

A checkerboard model trained for 30,000 steps:

| Sampler | MMD ×1000 |
|---|---:|
| DDIM, 20 steps | 2.0 |
| DDIM, 50 steps | 0.9 |
| DDIM, 200 steps | 0.4 |
| Ancestral, 200 steps | 0.1 |

A scatter plot showed DDIM-50 shrinking the squares and joining them with filaments while ancestral sampling filled them evenly. Point-set evaluation was switched to ancestral sampling with all steps, and the sampler comparison became experiment E8.

## 6. Budget

Digit training measured at about 0.06 s per step with two runs in parallel. 2,000 steps (two minutes) was chosen so that 27 digit runs and 12 point runs would finish in about 40 minutes.

## 7. Full study: 39 runs, 73 CPU-minutes

Outcomes against expectations:

| Expectation | Outcome |
|---|---|
| Noise prediction is clearly the best target | Best on Fréchet distance by a margin inside the seed range; lowest class accuracy; highest diversity. |
| Cosine beats linear | Yes for all three targets on Fréchet distance. |
| Weight averaging helps | Fréchet 11.6 against 13.6, ranges touching. |
| Small training sets are memorised | Strongly: 97.6% close copies at 71 digits. |
| The full training set is not memorised | Yes: 2.7%, below the 5% real digits score. |
| DDIM is better at few steps, ancestral at many | Yes, crossing between 10 and 20 steps on digits. |
| Moderate guidance improves Fréchet distance | No. Scale 1 is the minimum; every larger scale is worse. |

## 8. Presentation

- The sampler figure first drew the digit Fréchet panel on a log axis, which left one labelled tick; changed to linear from zero.
- The guidance figure's long axis labels ran into each other; shortened, with the explanation moved to the title.
- The target figure's legend sat on top of the bars; moved below the axis.

## Not done

- More seeds.
- A model-size sweep for the memorisation experiment.
- Loss weighting across noise levels (for example by signal-to-noise ratio), which is where prediction targets differ most in practice.
- Higher-order samplers.
- Longer training.
- Larger images. Nothing bundled offline was available beyond 8×8 digits.
