"""Turn the results store into figures, tables and viewer data."""
from __future__ import annotations

import json
from pathlib import Path

from diffusion.report.figures import FIGURES
from diffusion.report.tables import write_tables
from diffusion.store import Store


def viewer_data(store: Store) -> dict:
    """What the denoising viewer (viewer/) needs: recorded trajectories from noise to sample."""
    clouds = store.get("samples", "point_clouds")
    return {"digits": store.get("samples", "digit_trajectory"),
            "points": {name: {"trajectory": c["trajectory"], "true": c["true"][:400]} for name, c in clouds.items()}}


def build_report(store: Store, runs_dir: Path, results: Path, quiet: bool = False) -> list[str]:
    results = Path(results)
    (results / "figures").mkdir(parents=True, exist_ok=True)
    written = [figure(store, results / "figures") for figure in FIGURES]
    write_tables(store, results)
    (results / "viewer_data.json").write_text(json.dumps(viewer_data(store)))
    if not quiet:
        print(f"wrote {len(written)} figures, tables.md, summary.json and viewer_data.json to {results}")
    return written
