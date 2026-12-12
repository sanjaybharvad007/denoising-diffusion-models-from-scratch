# Reproducing and extending

## Timings

Two CPU cores, no GPU, one thread per process, two processes.

| Stage | Command | Time |
|---|---|---:|
| Train 39 runs | `python -m diffusion train` | about 40 minutes wall, 73 CPU-minutes |
| Eleven experiments | `python -m diffusion analyze` | about 13 minutes (8 of them the point-set sampler sweep) |
| Report | `python -m diffusion report` | about 10 s |
| Python tests | `python -m pytest -q` | about a minute and a half |

Per run: digits about 120 s, points about 85 s. Times were measured with other processes sharing the machine and are upper bounds.

## Disk

`runs/` is 28 MB and is not committed. `results/` is 6 MB and is: the SQLite store (2.7 MB, including the sample images behind the figures), the viewer's trajectories (1.7 MB), three models (1.3 MB) and the figures.

## Determinism

- Initial weights, batch order, noise, label dropout, data subsets and evaluation samples are all seeded.
- The judge classifier is trained with a fixed seed; a test checks that a fresh training run reproduces the committed weights.
- Each process uses one thread, so a run repeats exactly on one machine.
- Across machines, PyTorch versions or BLAS builds, low-order bits differ. Expect class accuracy to move by a few tenths of a point and Fréchet distance by up to about one.

What should hold anywhere: the model far below the Gaussian baseline on every point set; near-total copying at 71 training digits and almost none at 1,438; Fréchet distance flattening from 20 steps; guidance above 1 raising Fréchet distance.

`tests/test_shipped_results.py` checks the committed models against the committed numbers and involves no diffusion training.

## Adding a prediction target

In `diffusion/process.py`: add its name to `TARGETS`, its formula to `Diffusion.target`, and its inverse to `Diffusion.to_x0_eps`. Samplers, training and guidance work in terms of the implied clean sample and noise and need no change. The tests `test_every_target_recovers_the_same_x0_and_eps` and `test_sampling_with_a_perfect_denoiser_lands_on_the_data` are parametrised over `TARGETS` and will cover it.

## Adding a schedule

Add a branch to `make_schedule` in `diffusion/schedules.py` and the name to `SCHEDULES`. `test_schedules_go_from_clean_to_noise` checks the properties every schedule must have.

## Adding a point set

Add a branch to `sample_points` in `diffusion/data.py` and the name to `POINT_SETS`. Keep it inside [−2, 2]², the range samplers clip to. It joins the `points` sweep automatically.

## Adding a run or a sweep

Add a list to `all_runs` in `diffusion/registry.py`:

```python
"width": [digit_run(f"width{w}", s, model={"width": w}) for w in (16, 64) for s in SEEDS],
```

`python -m diffusion train --only width` trains it. If you change a run's configuration after training it, the runner stops with an error naming the run; delete its directory under `runs/` to retrain.

## Adding an experiment

1. Write `(store, runs_dir) -> None` in `diffusion/experiments/` and call `store.put(experiment, key, value)`.
2. Register it in `EXPERIMENTS` in `diffusion/experiments/__init__.py`.
3. For a figure, add a function to `diffusion/report/figures.py` that reads from the store and append it to `FIGURES`.
