"""The models and numbers committed under results/ must agree with each other and with the README."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from diffusion.data import DataConfig
from diffusion.evaluate import evaluate_digits, evaluate_points
from diffusion.metrics import load_or_train_classifier, train_classifier
from diffusion.train import load

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

pytestmark = pytest.mark.skipif(not (RESULTS / "models").exists(), reason="results/ not generated yet")


def test_shipped_digit_model_reproduces_its_stored_scores():
    model, diffusion, stored = load(RESULTS / "models" / "digits")
    assert stored["config"]["name"] == "digits-eps-cosine-s0"
    again = evaluate_digits(model, diffusion, DataConfig(**stored["config"]["data"]),
                            load_or_train_classifier(RESULTS / "models" / "classifier.pt"), n=stored["config"]["train"]["eval_samples"])
    for key, value in stored["scores"].items():
        assert again[key] == pytest.approx(value, abs=1e-4), key
    summary = json.loads((RESULTS / "summary.json").read_text())
    assert summary["runs"]["digits-eps-cosine-s0"]["scores"] == stored["scores"]


def test_shipped_judge_is_the_seeded_one():
    shipped = load_or_train_classifier(RESULTS / "models" / "classifier.pt")
    fresh, accuracy = train_classifier()
    assert all(torch.allclose(p, q, atol=1e-5) for p, q in zip(shipped.parameters(), fresh.parameters()))
    reference = json.loads((RESULTS / "summary.json").read_text())["experiments"]["reference"]["digits"]
    assert accuracy == pytest.approx(reference["class_accuracy"], abs=1e-6)


def test_shipped_point_model_reproduces_its_stored_scores():
    model, diffusion, stored = load(RESULTS / "models" / "checkerboard")
    again = evaluate_points(model, diffusion, "checkerboard")
    assert again["mmd"]["model"] == pytest.approx(stored["scores"]["mmd"]["model"], abs=1e-5)


def test_generate_script_runs_on_shipped_weights(capsys):
    spec = importlib.util.spec_from_file_location("generate", ROOT / "scripts" / "generate.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    result = script.generate(3, 4, steps=10)
    assert result["images"].shape == (4, 1, 8, 8) and len(result["judged"]) == 4
    rows = script.ascii_rows(result["images"])
    assert len(rows) == 8 and all(len(r) == 4 * 16 + 3 * 3 for r in rows)
    assert script.main(["--digit", "1", "--count", "3", "--steps", "10"]) == 0
    out = capsys.readouterr().out
    assert "3 samples of the digit 1" in out and "of 3 as requested" in out


def test_results_are_complete_and_shown_in_the_readme():
    summary = json.loads((RESULTS / "summary.json").read_text())
    assert len(summary["runs"]) == 39 and len(summary["experiments"]) == 10
    figures = sorted(p.name for p in (RESULTS / "figures").glob("*.png"))
    assert len(figures) == 7
    readme = (ROOT / "README.md").read_text()
    for name in figures:
        assert f"results/figures/{name}" in readme, f"{name} is not shown in the README"
