"""Training a denoiser, and saving the result."""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from diffusion.data import DataConfig, sample_points, training_digits
from diffusion.evaluate import evaluate_digits, evaluate_points
from diffusion.metrics import load_or_train_classifier
from diffusion.models import NULL_CLASS, ModelConfig, build_model, num_params
from diffusion.process import Diffusion, DiffusionConfig


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 3000
    batch: int = 128
    lr: float = 1e-3              # peak; decays along a half cosine to a tenth of this
    ema: float = 0.995            # decay of the weight average used for sampling; 0 samples from the raw weights
    label_dropout: float = 0.1    # share of labels replaced by "no class", for classifier-free guidance
    log_every: int = 250
    eval_samples: int = 1000
    seed: int = 0

    def __post_init__(self):
        if not 0.0 <= self.ema < 1.0:
            raise ValueError("ema must be in [0, 1)")
        if not 0.0 <= self.label_dropout <= 1.0:
            raise ValueError("label_dropout is a probability")
        if self.steps < 1 or self.batch < 1:
            raise ValueError("steps and batch must be positive")


@dataclass(frozen=True)
class RunConfig:
    name: str
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "RunConfig":
        return RunConfig(d["name"], DataConfig(**d["data"]), ModelConfig(**d["model"]), DiffusionConfig(**d["diffusion"]),
                         TrainConfig(**d["train"]))


def loss_fn(model, diffusion: Diffusion, x0: torch.Tensor, y: torch.Tensor | None, generator: torch.Generator) -> torch.Tensor:
    """Squared error between the network output and its target at a uniformly random step per sample."""
    t = torch.randint(0, diffusion.T, (x0.shape[0],), generator=generator)
    noise = torch.randn(x0.shape, generator=generator)
    return F.mse_loss(model(diffusion.q_sample(x0, t, noise), t, y), diffusion.target(x0, t, noise))


@torch.no_grad()
def ema_update(average, model, decay: float) -> None:
    for a, p in zip(average.parameters(), model.parameters()):
        a.mul_(decay).add_(p, alpha=1 - decay)


def build(cfg: RunConfig) -> tuple[torch.nn.Module, Diffusion]:
    return build_model(cfg.data.is_points, cfg.model), Diffusion(cfg.diffusion)


def train(cfg: RunConfig, out_dir: Path | None = None, classifier_path: Path | None = None) -> dict:
    """Train one run. Returns (and optionally writes) its config, loss curve and evaluation."""
    started = time.perf_counter()
    model, diffusion = build(cfg)
    average = copy.deepcopy(model) if cfg.train.ema > 0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=0.0)
    generator = torch.Generator().manual_seed(cfg.train.seed)
    points = cfg.data.is_points
    if not points:
        train_x, train_y = training_digits(cfg.data)
    history, running = [], 0.0
    for step in range(1, cfg.train.steps + 1):
        if points:
            x0, y = sample_points(cfg.data.dataset, cfg.train.batch, generator), None      # fresh samples every step
        else:
            idx = torch.randint(0, len(train_x), (cfg.train.batch,), generator=generator)
            x0, y = train_x[idx], train_y[idx].clone()
            y[torch.rand(len(y), generator=generator) < cfg.train.label_dropout] = NULL_CLASS
        for group in optimizer.param_groups:
            group["lr"] = cfg.train.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - 1) / cfg.train.steps)))
        loss = loss_fn(model, diffusion, x0, y, generator)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if average is not None:
            # warm-up: early on, average over a short window so the random initial weights are forgotten quickly
            ema_update(average, model, min(cfg.train.ema, (1 + step) / (10 + step)))
        running += float(loss.detach())
        if step % cfg.train.log_every == 0 or step == cfg.train.steps:
            window = cfg.train.log_every if step % cfg.train.log_every == 0 else step % cfg.train.log_every
            history.append({"step": step, "loss": running / window})
            running = 0.0
    final = average if average is not None else model
    if points:
        scores = evaluate_points(final, diffusion, cfg.data.dataset)
    else:
        if classifier_path is None:
            classifier_path = (Path(out_dir).parent if out_dir is not None else Path("runs")) / "classifier.pt"
        scores = evaluate_digits(final, diffusion, cfg.data, load_or_train_classifier(classifier_path), n=cfg.train.eval_samples)
    result = {"config": cfg.to_dict(), "history": history, "scores": scores, "params": num_params(model),
              "train_size": None if points else len(train_x), "seconds": round(time.perf_counter() - started, 1)}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(final.state_dict(), out_dir / "model.pt")
        (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    return result


def load(run_dir: Path | str) -> tuple[torch.nn.Module, Diffusion, dict]:
    """A trained denoiser (the weights used for sampling), its diffusion process and its stored result."""
    result = json.loads((Path(run_dir) / "result.json").read_text())
    model, diffusion = build(RunConfig.from_dict(result["config"]))
    model.load_state_dict(torch.load(Path(run_dir) / "model.pt", weights_only=True))
    return model.eval(), diffusion, result
