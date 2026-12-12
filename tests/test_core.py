import math

import pytest
import torch

from diffusion.data import POINT_SETS, DataConfig, load_digits, sample_points, training_digits
from diffusion.models import NULL_CLASS, DigitDenoiser, ModelConfig, PointDenoiser, build_model, num_params, timestep_embedding
from diffusion.process import TARGETS, Diffusion, DiffusionConfig
from diffusion.samplers import predict, sample, step_sequence
from diffusion.schedules import SCHEDULES, make_schedule


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------------------- data

@pytest.mark.parametrize("name", POINT_SETS)
def test_point_sets_are_bounded_seeded_and_not_gaussian(name):
    a, b, c = sample_points(name, 4000, gen(1)), sample_points(name, 4000, gen(1)), sample_points(name, 4000, gen(2))
    assert a.shape == (4000, 2) and torch.equal(a, b) and not torch.equal(a, c)
    assert a.abs().max() < 2.0 and a.std(dim=0).min() > 0.3
    hist = torch.histogramdd(a, bins=8, range=[-1.6, 1.6, -1.6, 1.6]).hist
    assert (hist == 0).sum() >= 12                       # structured: many empty cells, unlike a Gaussian blob


def test_point_set_geometry():
    rings = sample_points("rings", 4000, gen(0)).norm(dim=1)
    assert ((rings - 0.5).abs() < 0.2).float().mean() == pytest.approx(0.5, abs=0.05)
    assert (((rings - 0.5).abs() < 0.2) | ((rings - 1.2).abs() < 0.2)).all()
    g = sample_points("gaussians", 4000, gen(0))
    angle = torch.atan2(g[:, 1], g[:, 0]) / (math.pi / 4)
    assert (angle - angle.round()).abs().max() < 0.5 and len(angle.round().remainder(8).unique()) == 8
    cb = (sample_points("checkerboard", 4000, gen(0)) + 1.5) / 0.75
    assert ((cb[:, 0].floor() + cb[:, 1].floor()) % 2 == 0).all()
    with pytest.raises(ValueError):
        sample_points("spiral", 10, gen())


def test_digits_split_is_fixed_scaled_and_disjoint():
    d, again = load_digits(), load_digits()
    assert d["train_x"].shape == (1438, 1, 8, 8) and d["test_x"].shape == (359, 1, 8, 8)
    assert torch.equal(d["train_x"], again["train_x"])
    assert d["train_x"].min() == -1 and d["train_x"].max() == 1
    assert set(d["train_y"].tolist()) == set(range(10))
    flat_train = {tuple(v.flatten().tolist()) for v in d["train_x"]}
    overlap = sum(tuple(v.flatten().tolist()) in flat_train for v in d["test_x"])
    assert overlap <= 2                                  # the source data has a couple of exact duplicates at most


def test_training_subsets_are_seeded_and_validated():
    full, _ = training_digits(DataConfig())
    a, ya = training_digits(DataConfig(fraction=0.1, seed=1))
    b, _ = training_digits(DataConfig(fraction=0.1, seed=1))
    c, _ = training_digits(DataConfig(fraction=0.1, seed=2))
    assert len(full) == 1438 and len(a) == 143 and len(ya) == 143 and torch.equal(a, b) and not torch.equal(a, c)
    assert DataConfig("moons").is_points and not DataConfig().is_points
    for bad in (dict(dataset="cats"), dict(fraction=0.0), dict(fraction=1.5)):
        with pytest.raises(ValueError):
            DataConfig(**bad)


# ---------------------------------------------------------------------------- schedules

@pytest.mark.parametrize("name", SCHEDULES)
@pytest.mark.parametrize("T", [50, 200, 1000])
def test_schedules_go_from_clean_to_noise(name, T):
    s = make_schedule(name, T)
    assert s.T == T and s.betas.dtype == torch.float64
    assert ((s.betas > 0) & (s.betas < 1)).all()
    assert (s.alpha_bar[1:] < s.alpha_bar[:-1]).all()                    # strictly more noise at every step
    assert s.alpha_bar[0] > 0.98 and s.alpha_bar[-1] < 0.01              # starts nearly clean, ends nearly pure noise
    assert torch.allclose(s.alpha_bar, torch.cumprod(1 - s.betas, 0))
    assert (s.snr()[1:] < s.snr()[:-1]).all()


def test_cosine_keeps_more_signal_in_the_middle_than_linear():
    lin, cos = make_schedule("linear", 200), make_schedule("cosine", 200)
    assert cos.alpha_bar[100] > lin.alpha_bar[100] + 0.2
    with pytest.raises(ValueError):
        make_schedule("quadratic", 10)
    with pytest.raises(ValueError):
        make_schedule("linear", 1)


# ---------------------------------------------------------------------------- forward process and targets

def test_q_sample_has_the_scheduled_mean_and_variance():
    d = Diffusion(DiffusionConfig(T=100))
    x0 = torch.full((20000, 2), 0.7)
    for t in (0, 40, 99):
        ab = float(d.schedule.alpha_bar[t])
        xt = d.q_sample(x0, torch.full((20000,), t), torch.randn(20000, 2, generator=gen(t)))
        assert xt.mean() == pytest.approx(0.7 * ab ** 0.5, abs=0.02)
        assert xt.var() == pytest.approx(1 - ab, abs=0.03)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("shape", [(6, 2), (6, 1, 8, 8)])
def test_every_target_recovers_the_same_x0_and_eps(target, shape):
    d = Diffusion(DiffusionConfig(T=100, target=target))
    x0, eps = torch.randn(shape, generator=gen(1)), torch.randn(shape, generator=gen(2))
    t = torch.tensor([0, 10, 30, 50, 80, 95])
    xt = d.q_sample(x0, t, eps)
    x0_hat, eps_hat = d.to_x0_eps(xt, t, d.target(x0, t, eps))          # a perfect network output
    assert torch.allclose(x0_hat, x0, atol=2e-3) and torch.allclose(eps_hat, eps, atol=2e-3)


def test_configs_are_validated():
    with pytest.raises(ValueError):
        DiffusionConfig(target="score")
    with pytest.raises(ValueError):
        DiffusionConfig(schedule="sigmoid")
    with pytest.raises(ValueError):
        ModelConfig(width=20)


# ---------------------------------------------------------------------------- models

def test_timestep_embedding_distinguishes_steps():
    e = timestep_embedding(torch.arange(200), 32)
    assert e.shape == (200, 32) and e.abs().max() <= 1
    assert torch.cdist(e, e).fill_diagonal_(9).min() > 0.05              # no two steps share an embedding


def test_denoisers_keep_shape_and_use_their_conditioning():
    point = PointDenoiser(ModelConfig())
    x, t = torch.randn(5, 2), torch.tensor([0, 1, 50, 100, 199])
    assert point(x, t).shape == (5, 2)
    assert not torch.allclose(point(x, t), point(x, t.flip(0)))
    digit = DigitDenoiser(ModelConfig())
    img, y = torch.randn(5, 1, 8, 8), torch.tensor([0, 1, 2, 3, 4])
    out = digit(img, t, y)
    assert out.shape == (5, 1, 8, 8)
    assert not torch.allclose(out, digit(img, t, y + 1))                 # depends on the label
    assert not torch.allclose(out, digit(img, t.flip(0), y))             # and on the step
    assert torch.equal(digit(img, t, None), digit(img, t, torch.full((5,), NULL_CLASS)))
    assert isinstance(build_model(True, ModelConfig()), PointDenoiser) and isinstance(build_model(False, ModelConfig()), DigitDenoiser)
    assert 20_000 < num_params(point) < 100_000 and 100_000 < num_params(digit) < 400_000


def test_models_are_seeded():
    a, b, c = (DigitDenoiser(ModelConfig(seed=s)) for s in (0, 0, 1))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not all(torch.equal(p, q) for p, q in zip(a.parameters(), c.parameters()))


# ---------------------------------------------------------------------------- samplers

class Oracle(torch.nn.Module):
    """A 'network' that knows the data is a single point and returns the exact target for it."""

    def __init__(self, diffusion, point):
        super().__init__()
        self.d, self.point = diffusion, point

    def forward(self, x, t, y=None):
        x0 = self.point.expand_as(x)
        a, s = self.d._coef(self.d.sqrt_ab, t, x), self.d._coef(self.d.sqrt_1m_ab, t, x)
        eps = (x - a * x0) / s
        return self.d.target(x0, t, eps)


def test_step_sequence():
    assert step_sequence(200, 200) == list(range(199, -1, -1))
    assert step_sequence(200, 5) == [199, 149, 100, 50, 0]
    assert step_sequence(200, 1) == [199]
    seq = step_sequence(200, 37)
    assert len(seq) == 37 and seq[0] == 199 and seq[-1] == 0 and seq == sorted(seq, reverse=True)
    for bad in (0, 201):
        with pytest.raises(ValueError):
            step_sequence(200, bad)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("eta", [0.0, 1.0])
@pytest.mark.parametrize("steps", [3, 20, 100])
def test_sampling_with_a_perfect_denoiser_lands_on_the_data(target, eta, steps):
    d = Diffusion(DiffusionConfig(T=100, target=target))
    point = torch.tensor([[0.3, -0.8]])
    out = sample(Oracle(d, point), d, (50, 2), gen(0), steps=steps, eta=eta)
    assert torch.allclose(out, point.expand(50, 2), atol=1e-3)


def test_ddim_is_deterministic_given_the_noise_and_ancestral_is_not():
    d = Diffusion(DiffusionConfig(T=50))
    model = PointDenoiser(ModelConfig())
    a = sample(model, d, (8, 2), gen(3), steps=10, eta=0.0)
    b = sample(model, d, (8, 2), gen(3), steps=10, eta=0.0)
    assert torch.equal(a, b)
    x, traj = sample(model, d, (8, 2), gen(3), steps=10, eta=0.0, return_trajectory=True)
    assert traj.shape == (11, 8, 2) and torch.equal(traj[-1], x) and torch.equal(x, a)
    assert torch.equal(traj[0], torch.randn((8, 2), generator=gen(3)))                 # starts from the seeded noise
    noisy = sample(model, d, (8, 2), gen(3), steps=10, eta=1.0)
    assert not torch.allclose(noisy, a)
    assert model.training                                                            # sampling restores train mode


def test_guidance_scales_and_clipping():
    d = Diffusion(DiffusionConfig(T=50))
    model = DigitDenoiser(ModelConfig()).eval()
    x, t, y = torch.randn(4, 1, 8, 8), torch.full((4,), 30), torch.tensor([1, 2, 3, 4])
    _, uncond = predict(model, d, x, t, None, 1.0, None)
    _, cond = predict(model, d, x, t, y, 1.0, None)
    _, zero = predict(model, d, x, t, y, 0.0, None)
    _, strong = predict(model, d, x, t, y, 3.0, None)
    assert torch.allclose(zero, uncond) and not torch.allclose(cond, uncond)
    assert torch.allclose(strong, uncond + 3.0 * (cond - uncond), atol=1e-5)
    x0, eps = predict(model, d, x * 5, t, y, 3.0, 1.0)
    assert x0.abs().max() <= 1.0
    a, s = d.sqrt_ab[30], d.sqrt_1m_ab[30]
    assert torch.allclose(a * x0 + s * eps, x * 5, atol=1e-4)                          # still explains the input exactly
    imgs = sample(model, d, (4, 1, 8, 8), gen(0), steps=5, y=y, guidance=2.0, clip=1.0)
    assert imgs.shape == (4, 1, 8, 8) and imgs.abs().max() <= 1.0 + 1e-5
