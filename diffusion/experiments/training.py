"""Experiments that compare trained runs using the evaluation stored with each one."""
from __future__ import annotations

from pathlib import Path

from diffusion.data import POINT_SETS, load_digits
from diffusion.experiments.common import digit_summary, judge
from diffusion.metrics import digit_reference
from diffusion.process import SCHEDULES, TARGETS
from diffusion.registry import BASELINE, FRACTIONS, point_seeds, seeds_of
from diffusion.stats import summarise
from diffusion.store import Store


def reference(store: Store, runs_dir: Path) -> None:
    """E1. What real digits score on every metric: the yardstick for everything else."""
    d = load_digits()
    store.put("reference", "digits", {**digit_reference(judge(runs_dir), d["train_x"], d["train_y"], d["test_x"], d["test_y"]),
                                      "train_size": len(d["train_x"]), "test_size": len(d["test_x"])})


def targets(store: Store, runs_dir: Path) -> None:
    """E2. Three prediction targets under two noise schedules."""
    for target in TARGETS:
        for schedule in SCHEDULES:
            store.put("targets", f"{target}-{schedule}", digit_summary(store, f"{target}-{schedule}"))


def ema(store: Store, runs_dir: Path) -> None:
    """E3. Sampling from averaged weights against sampling from the raw ones."""
    store.put("ema", "ema", digit_summary(store, BASELINE))
    store.put("ema", "no_ema", digit_summary(store, "no_ema"))


def data_size(store: Store, runs_dir: Path) -> None:
    """E4. Does a model trained on fewer digits copy them?"""
    for fraction in FRACTIONS + (1.0,):
        setting = BASELINE if fraction == 1.0 else f"frac{fraction}"
        store.put("data_size", f"{fraction:g}", {"fraction": fraction, **digit_summary(store, setting)})


def points(store: Store, runs_dir: Path) -> None:
    """E7. Four 2-D distributions with exact samplers."""
    for dataset in POINT_SETS:
        rows = [store.run(name) for name in point_seeds(dataset)]
        store.put("points", dataset, {metric: {who: summarise([r["scores"][metric][who] for r in rows])
                                               for who in ("model", "floor", "gaussian")} for metric in ("mmd", "sw")})


def loss_curves(store: Store, runs_dir: Path) -> None:
    """E11. Training loss of the baseline and of the smallest-data runs."""
    for setting in (BASELINE, "frac0.05"):
        histories = [store.run(name)["history"] for name in seeds_of(setting)]
        store.put("loss_curves", setting, {"step": [h["step"] for h in histories[0]],
                                           "loss": [summarise([h[i]["loss"] for h in histories]) for i in range(len(histories[0]))]})
