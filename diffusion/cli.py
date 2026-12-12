"""Command line: python -m diffusion {train,analyze,report,all,list}."""
from __future__ import annotations

import argparse
from pathlib import Path

from diffusion.registry import all_runs
from diffusion.runner import run_all
from diffusion.store import Store


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diffusion", description=__doc__)
    parser.add_argument("command", choices=["train", "analyze", "report", "all", "list"])
    parser.add_argument("--only", nargs="*", help="sweeps (for train) or experiments (for analyze) to run")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    runs_dir, results = Path(args.runs_dir), Path(args.results_dir)
    store = Store(results / "results.sqlite")

    if args.command in ("train", "all"):
        sweeps = all_runs()
        if args.only and args.command == "train":
            unknown = set(args.only) - set(sweeps)
            if unknown:
                parser.error(f"unknown sweeps {sorted(unknown)}; choose from {sorted(sweeps)}")
            sweeps = {k: v for k, v in sweeps.items() if k in args.only}
        trained = run_all(sweeps, runs_dir, store, workers=args.workers)
        print(f"{trained} runs trained, {len(store.runs())} in the store")
    if args.command in ("analyze", "all"):
        from diffusion.experiments import run_experiments
        run_experiments(store, runs_dir, only=args.only if args.command == "analyze" else None)
    if args.command in ("report", "all"):
        from diffusion.report import build_report
        build_report(store, runs_dir, results)
    if args.command == "list":
        for r in store.runs():
            scores = r["scores"]
            if "mmd" in scores:
                text = f"mmd {scores['mmd']['model']:.4f} (floor {scores['mmd']['floor']:.4f}, gaussian {scores['mmd']['gaussian']:.4f})"
            else:
                text = (f"class acc {100 * scores['class_accuracy']:5.1f}%  frechet {scores['frechet']:6.2f}  "
                        f"close copies {100 * scores['close_copies']:5.1f}%")
            print(f"{r['name']:<28} {r['sweep']:<10} {text}")


if __name__ == "__main__":
    main()
