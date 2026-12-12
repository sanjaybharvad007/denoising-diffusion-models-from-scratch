import pytest

from diffusion.data import POINT_SETS, DataConfig
from diffusion.model_defaults import DIGIT_TRAIN, POINT_TRAIN
from diffusion.models import ModelConfig
from diffusion.process import DiffusionConfig
from diffusion.registry import BASELINE, SEEDS, all_runs, point_seeds, seeds_of
from diffusion.runner import finished, run_all
from diffusion.store import Store
from diffusion.train import RunConfig, TrainConfig


def tiny(name, **diffusion):
    return RunConfig(name, DataConfig("moons"), ModelConfig(width=8), DiffusionConfig(T=10, **diffusion),
                     TrainConfig(steps=4, batch=8, log_every=2, label_dropout=0.0))


def test_store_roundtrips_runs_and_measurements(tmp_path):
    store = Store(tmp_path / "deep" / "r.sqlite")
    store.put_run("a", "targets", {"config": {"name": "a"}, "scores": {"x": 1}})
    store.put_run("b", "points", {"config": {"name": "b"}, "scores": {}})
    assert [r["name"] for r in store.runs()] == ["a", "b"] and [r["name"] for r in store.runs("points")] == ["b"]
    assert store.run("a")["scores"] == {"x": 1} and store.run("a")["sweep"] == "targets"
    store.put("exp", "k", {"x": [1, 2.5, None]})
    store.put("exp", "k", {"x": [3]})
    assert store.get("exp", "k") == {"x": [3]} and store.experiment("exp") == {"k": {"x": [3]}} and store.experiment("none") == {}
    for missing in (lambda: store.get("exp", "nope"), lambda: store.run("nope")):
        with pytest.raises(KeyError):
            missing()
    assert store.query("SELECT COUNT(*) FROM runs") == [(2,)]
    with pytest.raises(ValueError):
        store.query("DELETE FROM runs")
    store.close()
    assert Store(tmp_path / "deep" / "r.sqlite").get("exp", "k") == {"x": [3]}


def test_runner_trains_in_parallel_caches_and_rejects_changed_configs(tmp_path):
    store = Store(tmp_path / "r.sqlite")
    sweeps = {"points": [tiny("a"), tiny("b")], "targets": [tiny("c", target="v")]}
    assert run_all(sweeps, tmp_path / "runs", store, workers=2, quiet=True) == 3
    assert {r["name"]: r["sweep"] for r in store.runs()} == {"a": "points", "b": "points", "c": "targets"}
    assert (tmp_path / "runs" / "c" / "model.pt").exists() and (tmp_path / "runs" / "classifier.pt").exists()
    assert finished(tiny("a"), tmp_path / "runs")["scores"] == store.run("a")["scores"]
    assert finished(tiny("zzz"), tmp_path / "runs") is None
    fresh = Store(tmp_path / "other.sqlite")
    assert run_all(sweeps, tmp_path / "runs", fresh, quiet=True) == 0 and len(fresh.runs()) == 3
    with pytest.raises(RuntimeError, match="different config"):
        run_all({"points": [tiny("a", schedule="linear")]}, tmp_path / "runs", store, quiet=True)


def test_registry_changes_one_thing_per_digit_sweep():
    sweeps = all_runs()
    names = [cfg.name for cfgs in sweeps.values() for cfg in cfgs]
    assert len(names) == len(set(names)) == 39
    base = {cfg.model.seed: cfg.to_dict() for cfg in sweeps["targets"] if cfg.name.startswith(f"digits-{BASELINE}-")}
    assert len(base) == len(SEEDS)
    for sweep in ("targets", "ema", "data_size"):
        for cfg in sweeps[sweep]:
            assert cfg.model.seed == cfg.train.seed == cfg.data.seed
            ref, mine = base[cfg.model.seed], cfg.to_dict()
            changed = {(part, k) for part in ("data", "model", "diffusion", "train") for k in ref[part] if ref[part][k] != mine[part][k]}
            if sweep == "targets":
                assert changed <= {("diffusion", "target"), ("diffusion", "schedule")}, cfg.name
            else:
                assert len(changed) == 1, (cfg.name, changed)
    assert all(cfg.train == DIGIT_TRAIN.__class__(**{**DIGIT_TRAIN.__dict__, "seed": cfg.train.seed}) for cfg in sweeps["data_size"])


def test_point_runs_and_name_helpers():
    points = all_runs()["points"]
    assert {cfg.data.dataset for cfg in points} == set(POINT_SETS) and len(points) == 12
    assert all(cfg.train.steps == POINT_TRAIN.steps and cfg.train.label_dropout == 0.0 for cfg in points)
    every = {cfg.name for cfgs in all_runs().values() for cfg in cfgs}
    assert set(seeds_of(BASELINE)) | set(seeds_of("no_ema")) | set(seeds_of("frac0.05")) | set(point_seeds("rings")) <= every
    assert seeds_of("v-linear") == ["digits-v-linear-s0", "digits-v-linear-s1", "digits-v-linear-s2"]
