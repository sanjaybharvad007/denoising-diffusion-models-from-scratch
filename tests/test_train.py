import json

import pytest
import torch

from diffusion.data import DataConfig, load_digits, sample_points
from diffusion.evaluate import balanced_labels, evaluate_points, generate_digits
from diffusion.metrics import (Classifier, class_spread, digit_metrics, digit_reference, frechet_distance, gaussian_fit_samples,
                               load_or_train_classifier, mmd, nearest_distance, sliced_wasserstein)
from diffusion.models import ModelConfig
from diffusion.process import Diffusion, DiffusionConfig
from diffusion.train import RunConfig, TrainConfig, build, ema_update, load, loss_fn, train


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.fixture(scope="session")
def judge(tmp_path_factory):
    torch.set_num_threads(1)
    return load_or_train_classifier(tmp_path_factory.mktemp("judge") / "classifier.pt")


# ---------------------------------------------------------------------------- point metrics

def test_point_distances_rank_same_shifted_and_gaussian():
    a, b = sample_points("rings", 1500, gen(1)), sample_points("rings", 1500, gen(2))
    blob = gaussian_fit_samples(a, 1500, gen(3))
    for distance in (sliced_wasserstein, mmd):
        same, shifted, gaussian = distance(a, b), distance(a + 0.3, b), distance(blob, b)
        assert same < gaussian and same < shifted, distance.__name__
    assert sliced_wasserstein(a, a) == 0.0 and abs(mmd(a, b)) < 5e-3
    assert sliced_wasserstein(a + torch.tensor([0.5, 0.0]), a) == pytest.approx(0.5 * 2 / torch.pi, rel=0.15)
    assert torch.allclose(blob.mean(0), a.mean(0), atol=0.08) and torch.allclose(torch.cov(blob.T), torch.cov(a.T), atol=0.08)
    with pytest.raises(ValueError):
        sliced_wasserstein(a, b[:10])


def test_mmd_sees_blur_that_sliced_wasserstein_barely_does():
    a, b = sample_points("rings", 1500, gen(1)), sample_points("rings", 1500, gen(2))
    blurred = b + 0.12 * torch.randn(b.shape, generator=gen(3))
    assert mmd(blurred, a) > 8 * abs(mmd(b, a))
    assert sliced_wasserstein(blurred, a) < 2 * sliced_wasserstein(b, a)


# ---------------------------------------------------------------------------- digit metrics

def test_frechet_distance_known_values():
    x = torch.randn(4000, 3, generator=gen(0))
    assert frechet_distance(x, x) == pytest.approx(0.0, abs=1e-6)
    assert frechet_distance(x + torch.tensor([2.0, 0.0, 0.0]), x) == pytest.approx(4.0, abs=1e-6)      # squared mean shift
    expected = float(torch.cov(x.T).trace() + x.mean(0).pow(2).sum())                                 # tr(4C + C - 4C) + |mean|^2
    assert frechet_distance(2 * x, x) == pytest.approx(expected, rel=1e-4)
    assert frechet_distance(x, torch.randn(4000, 3, generator=gen(1))) < 0.02


def test_nearest_distance_and_class_spread():
    ref = torch.zeros(3, 1, 8, 8)
    ref[1] += 1.0
    ref[2] += 3.0
    values, index = nearest_distance(torch.full((2, 1, 8, 8), 0.9), ref)
    assert index.tolist() == [1, 1] and values == pytest.approx([0.1 * 8] * 2, abs=1e-5)
    assert nearest_distance(ref, ref).values.tolist() == [0, 0, 0]
    assert nearest_distance(ref, ref, exclude_self=True).values == pytest.approx([8.0, 8.0, 16.0])
    x = torch.cat([torch.zeros(4, 1, 8, 8), torch.tensor([0.0, 2.0]).view(2, 1, 1, 1).expand(2, 1, 8, 8)])
    y = torch.tensor([0, 0, 0, 0, 1, 1])
    assert class_spread(x, y) == pytest.approx((0.0 + 2 ** 0.5) / 2)


def test_judge_and_reference_scores(judge, tmp_path):
    d = load_digits()
    ref = digit_reference(judge, d["train_x"], d["train_y"], d["test_x"], d["test_y"])
    assert ref["class_accuracy"] > 0.95 and ref["frechet"] < 25
    replay = ref["train_as_samples"]
    assert replay["close_copies"] == 1.0 and replay["nearest_train_median"] == 0.0 and replay["class_accuracy"] > 0.98
    held_out = digit_metrics(d["test_x"], d["test_y"], judge, d["train_x"], d["train_y"], d["test_x"], d["test_y"])
    assert held_out["close_copies"] == pytest.approx(0.05, abs=0.01) and held_out["diversity_ratio"] == pytest.approx(1.0)
    assert held_out["frechet"] == pytest.approx(0.0, abs=1e-6)
    noise = torch.rand(200, 1, 8, 8, generator=gen(0)) * 2 - 1
    junk = digit_metrics(noise, balanced_labels(200), judge, d["train_x"], d["train_y"], d["test_x"], d["test_y"])
    assert junk["class_accuracy"] < 0.3 and junk["frechet"] > 10 * ref["frechet"] and junk["close_copies"] == 0.0
    again = load_or_train_classifier(tmp_path / "c.pt")                       # retrained from scratch: same weights
    assert all(torch.equal(p, q) for p, q in zip(again.parameters(), judge.parameters()))
    assert isinstance(again, Classifier) and not again.training


# ---------------------------------------------------------------------------- training

def tiny_points(**train):
    return RunConfig("p", DataConfig("gaussians"), ModelConfig(), DiffusionConfig(T=50),
                     TrainConfig(**{"steps": 400, "batch": 128, "log_every": 200, "label_dropout": 0.0, **train}))


def tiny_digits(**train):
    return RunConfig("d", DataConfig("digits", fraction=0.2), ModelConfig(width=16), DiffusionConfig(T=50),
                     TrainConfig(**{"steps": 30, "batch": 32, "log_every": 15, "eval_samples": 40, **train}))


def test_loss_is_low_for_a_perfect_denoiser_and_configs_roundtrip():
    cfg = tiny_points()
    model, diffusion = build(cfg)
    x0 = sample_points("gaussians", 64, gen(0))
    assert 0.3 < float(loss_fn(model, diffusion, x0, None, gen(1)).detach()) < 3.0     # untrained: about the variance of the target

    class Perfect(torch.nn.Module):
        def forward(self, x, t, y=None):
            a, s = diffusion._coef(diffusion.sqrt_ab, t, x), diffusion._coef(diffusion.sqrt_1m_ab, t, x)
            return (x - a * x0) / s

    assert float(loss_fn(Perfect(), diffusion, x0, None, gen(1))) < 1e-6
    assert RunConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    for bad in (dict(ema=1.0), dict(label_dropout=2.0), dict(steps=0)):
        with pytest.raises(ValueError):
            TrainConfig(**bad)


def test_ema_update_moves_the_average_towards_the_model():
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    before = [p.clone() for p in a.parameters()]
    ema_update(a, b, 0.9)
    for p, old, target in zip(a.parameters(), before, b.parameters()):
        assert torch.allclose(p, 0.9 * old + 0.1 * target)


def test_point_training_beats_the_gaussian_baseline_and_reloads(tmp_path):
    result = train(tiny_points(), tmp_path / "p")
    assert [h["step"] for h in result["history"]] == [200, 400] and result["train_size"] is None
    for name in ("sw", "mmd"):
        scores = result["scores"][name]
        assert scores["floor"] < scores["model"] < scores["gaussian"], name
    model, diffusion, stored = load(tmp_path / "p")
    assert stored == result == json.loads((tmp_path / "p" / "result.json").read_text())
    assert evaluate_points(model, diffusion, "gaussians")["mmd"]["model"] == pytest.approx(result["scores"]["mmd"]["model"])
    assert not model.training and diffusion.T == 50


def test_training_is_reproducible_and_seeded():
    a, b = train(tiny_points(steps=40, log_every=20)), train(tiny_points(steps=40, log_every=20))
    assert a["history"] == b["history"] and a["scores"] == b["scores"]
    assert train(tiny_points(steps=40, log_every=20, seed=1))["history"] != a["history"]


def test_digit_training_runs_scores_and_caches_the_judge(tmp_path):
    result = train(tiny_digits(), tmp_path / "d")
    assert set(result["scores"]) == {"class_accuracy", "frechet", "diversity_ratio", "close_copies", "nearest_train_median"}
    assert result["train_size"] == 287 and (tmp_path / "classifier.pt").exists() and result["params"] > 10_000
    assert result["history"][-1]["loss"] < result["history"][0]["loss"] * 1.2
    raw = train(tiny_digits(ema=0.0))
    assert raw["history"] == result["history"] and raw["scores"] != result["scores"]      # same training, different sampling weights


def test_generated_digits_are_balanced_bounded_and_seeded():
    model, diffusion = build(tiny_digits())
    x, y = generate_digits(model, diffusion, 25, seed=3, steps=4, chunk=10)
    assert x.shape == (25, 1, 8, 8) and x.abs().max() <= 1.0 + 1e-5
    assert y.tolist() == [i % 10 for i in range(25)] and torch.equal(balanced_labels(25), y)
    again, _ = generate_digits(model, diffusion, 25, seed=3, steps=4, chunk=10)
    assert torch.equal(x, again)
    assert isinstance(diffusion, Diffusion)
