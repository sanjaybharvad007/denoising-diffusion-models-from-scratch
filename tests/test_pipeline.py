"""End to end on a miniature registry: train every sweep, run all eleven experiments, build the report."""
import json
from dataclasses import replace

import pytest

from diffusion import registry
from diffusion.cli import main as cli_main
from diffusion.data import POINT_SETS
from diffusion.experiments import EXPERIMENTS, run_experiments
from diffusion.process import TARGETS
from diffusion.report import build_report
from diffusion.report.tables import num, table
from diffusion.runner import run_all
from diffusion.stats import summarise
from diffusion.store import Store


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    store = Store(root / "results" / "results.sqlite")

    def shrink(cfg):
        steps = 60 if cfg.data.is_points else 12
        return replace(cfg, model=replace(cfg.model, width=16), diffusion=replace(cfg.diffusion, T=20),
                       train=replace(cfg.train, steps=steps, batch=32, log_every=steps // 2, eval_samples=40))

    sweeps = {sweep: [shrink(cfg) for cfg in cfgs] for sweep, cfgs in registry.all_runs().items()}
    run_all(sweeps, root / "runs", store, workers=2, quiet=True)
    names = run_experiments(store, root / "runs", quiet=True,
                            samplers_digits={"step_counts": (5, 20), "n": 40}, samplers_points={"step_counts": (5, 20), "n": 300},
                            guidance={"scales": (0.0, 1.0, 3.0), "n": 40, "steps": 5}, error_by_noise={"levels": 4},
                            samples={"per_class": 2, "points_n": 400, "frames": 5})
    figures = build_report(store, root / "runs", root / "results", quiet=True)
    return root, store, names, figures


def test_every_experiment_ran_and_stored_something(pipeline):
    _, store, names, _ = pipeline
    assert names == list(EXPERIMENTS) and len(names) == 11
    for name in names:
        assert store.experiment(name), name
    assert set(store.experiment("targets")) == {f"{t}-{s}" for t in TARGETS for s in ("linear", "cosine")}
    assert set(store.experiment("points")) == set(POINT_SETS) == set(store.experiment("samplers_points"))


def test_summaries_agree_with_the_runs_behind_them(pipeline):
    _, store, _, _ = pipeline
    per_seed = [store.run(f"digits-v-linear-s{s}")["scores"]["frechet"] for s in registry.SEEDS]
    assert store.get("targets", "v-linear")["frechet"] == summarise(per_seed)
    assert store.get("ema", "ema") == store.get("targets", "eps-cosine")                   # the same baseline runs
    sizes = sorted(store.experiment("data_size").values(), key=lambda r: r["train_size"])
    assert [r["train_size"] for r in sizes] == [71, 287, 1438] and [r["fraction"] for r in sizes] == [0.05, 0.2, 1.0]
    ref = store.get("reference", "digits")
    assert ref["train_size"] == 1438 and ref["test_size"] == 359 and ref["train_as_samples"]["close_copies"] == 1.0
    moons = store.get("points", "moons")
    assert moons["mmd"]["floor"]["mean"] < moons["mmd"]["gaussian"]["mean"]


def test_sampling_experiments_have_the_right_shape(pipeline):
    _, store, _, _ = pipeline
    for name in ("ddim", "ancestral"):
        rows = store.get("samplers_digits", name)
        assert [r["steps"] for r in rows] == [5, 20] and all(0 <= r["class_accuracy"]["mean"] <= 1 for r in rows)
        assert [r["steps"] for r in store.get("samplers_points", "rings")[name]] == [5, 20]
    assert [r["scale"] for r in store.get("guidance", "digits")] == [0.0, 1.0, 3.0]
    err = store.get("error_by_noise", "x0")
    assert err["step"] == [0, 6, 13, 19] and len(err["x0_error"]) == 4
    assert err["signal_share"] == sorted(err["signal_share"], reverse=True)
    assert err["x0_error"][0]["mean"] < err["x0_error"][-1]["mean"]                        # less noise, easier to recover
    grids = store.get("samples", "digit_grids")
    assert len(grids["real"]) == len(grids["guidance_1"]) == len(grids["guidance_3"]) == 20 and len(grids["real"][0]) == 1
    pairs = store.get("samples", "nearest_pairs")
    assert pairs["frac0.05"]["train_size"] == 71 and len(pairs["eps-cosine"]["generated"]) == len(pairs["eps-cosine"]["distance"]) == 10
    trajectory = store.get("samples", "digit_trajectory")
    assert len(trajectory["frames"]) == 6 and len(trajectory["frames"][0]) == 10 and len(trajectory["frames"][0][0]) == 64
    cloud = store.get("samples", "point_clouds")["checkerboard"]
    assert len(cloud["true"]) == len(cloud["generated"]) == len(cloud["ddim10"]) == 400 and len(cloud["trajectory"]) == 6


def test_report_files(pipeline):
    root, _, _, figures = pipeline
    results = root / "results"
    assert len(figures) == 7
    for name in figures:
        assert (results / "figures" / name).stat().st_size > 8_000, name
    text = (results / "tables.md").read_text()
    for heading in ("## Yardstick: real digits (E1)", "## Prediction target and schedule (E2)", "## Weight averaging (E3)",
                    "## Training-set size (E4)", "## Sampling steps, digits (E5)", "## Guidance scale (E6)", "## Point sets (E7)",
                    "## Sampling steps, point sets (E8)", "## Error in the recovered digit by noise level (E9)", "## Runs"):
        assert heading in text, heading
    assert text.count("| digits-") == 27 and "| 71 |" in text
    summary = json.loads((results / "summary.json").read_text())
    assert set(summary["experiments"]) == set(EXPERIMENTS) - {"samples"} and len(summary["runs"]) == 39
    viewer = json.loads((results / "viewer_data.json").read_text())
    assert set(viewer["points"]) == set(POINT_SETS) and len(viewer["digits"]["labels"]) == 10
    assert len(viewer["points"]["moons"]["trajectory"][0]) == 400


def test_formatting_helpers():
    assert num({"mean": 0.9491, "min": 0.941, "max": 0.956}, 100) == "94.9 (94.1–95.6)" and num(0.5, 100) == "50.0"
    assert num(11.345, digits=2) == "11.35" or num(11.345, digits=2) == "11.34"
    assert table(["a", "b"], [[1, 2]]) == "| a | b |\n|---|---:|\n| 1 | 2 |"


def test_unknown_experiment_and_cli(pipeline, capsys):
    root, store, _, _ = pipeline
    with pytest.raises(ValueError, match="unknown experiments"):
        run_experiments(store, root / "runs", only=["nope"])
    assert run_experiments(store, root / "runs", only=["ema"], quiet=True) == ["ema"]
    cli_main(["list", "--runs-dir", str(root / "runs"), "--results-dir", str(root / "results")])
    out = capsys.readouterr().out
    assert "digits-eps-cosine-s0" in out and "class acc" in out and "rings-s2" in out and "mmd" in out
