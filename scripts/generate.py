"""Generate handwritten digits with the shipped model and print them in the terminal.

    python scripts/generate.py --digit 7 --count 6 --guidance 2 --steps 20

Uses the weights under results/models/, so nothing is trained. Also reports
what the judge classifier makes of each sample.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diffusion.data import DIGIT_RANGE  # noqa: E402
from diffusion.metrics import load_or_train_classifier  # noqa: E402
from diffusion.samplers import sample  # noqa: E402
from diffusion.train import load  # noqa: E402

INK = " .:-=+*#%@"                # ten levels from blank paper to full ink
MODELS = ROOT / "results" / "models"


def generate(digit: int, count: int, steps: int = 50, guidance: float = 1.0, eta: float = 0.0, seed: int = 0) -> dict:
    """``count`` samples of one digit, and the class the judge assigns to each."""
    torch.set_num_threads(1)
    model, diffusion, _ = load(MODELS / "digits")
    labels = torch.full((count,), digit, dtype=torch.long)
    images = sample(model, diffusion, (count, 1, 8, 8), torch.Generator().manual_seed(seed), steps=steps, eta=eta, y=labels,
                    guidance=guidance, clip=DIGIT_RANGE)
    with torch.no_grad():
        judged = load_or_train_classifier(MODELS / "classifier.pt")(images).argmax(1)
    return {"images": images, "judged": judged.tolist()}


def ascii_rows(images: torch.Tensor) -> list[str]:
    """Render ``[N, 1, 8, 8]`` images side by side, two characters per pixel."""
    levels = ((images.squeeze(1).clamp(-1, 1) + 1) / 2 * (len(INK) - 1)).round().long()
    return ["   ".join("".join(INK[v] * 2 for v in img[row].tolist()) for img in levels) for row in range(8)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--digit", type=int, default=7, choices=range(10))
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=0.0, help="0 = DDIM, 1 = ancestral")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = generate(args.digit, args.count, args.steps, args.guidance, args.eta, args.seed)
    print(f"{args.count} samples of the digit {args.digit}: {args.steps} steps, guidance {args.guidance:g}, eta {args.eta:g}\n")
    print("\n".join(ascii_rows(result["images"])))
    agreed = sum(j == args.digit for j in result["judged"])
    print(f"\nthe judge classifier reads them as: {' '.join(str(j) for j in result['judged'])}  ({agreed} of {args.count} as requested)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
