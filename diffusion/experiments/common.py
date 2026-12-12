"""Helpers shared by the experiments."""
from __future__ import annotations

from pathlib import Path

from diffusion.metrics import Classifier, load_or_train_classifier
from diffusion.registry import BASELINE, seeds_of
from diffusion.stats import summarise
from diffusion.store import Store
from diffusion.train import load

DIGIT_SCORES = ("class_accuracy", "frechet", "diversity_ratio", "close_copies", "nearest_train_median")


def judge(runs_dir: Path) -> Classifier:
    return load_or_train_classifier(Path(runs_dir) / "classifier.pt")


def digit_summary(store: Store, setting: str) -> dict:
    """Scores of a digit setting summarised over its seeds, plus the final training loss."""
    rows = [store.run(name) for name in seeds_of(setting)]
    out = {key: summarise([r["scores"][key] for r in rows]) for key in DIGIT_SCORES}
    out["final_loss"] = summarise([r["history"][-1]["loss"] for r in rows])
    out["train_size"] = rows[0]["train_size"]
    return out


def baseline_models(store: Store, runs_dir: Path, setting: str = BASELINE):
    """``(model, diffusion, stored result)`` for each seed of a digit setting."""
    return [load(Path(runs_dir) / name) for name in seeds_of(setting) if store.run(name)]


def summarise_dicts(rows: list[dict], keys=DIGIT_SCORES) -> dict:
    return {key: summarise([r[key] for r in rows]) for key in keys}
