"""One look for every figure: fixed colours per entity, thin marks, quiet axes."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
REFERENCE = "#9a9a9a"            # non-learned baselines and reference lines

# colour follows the entity, never its position in a chart
TARGET_COLOUR = {"eps": BLUE, "x0": ORANGE, "v": AQUA}
TARGET_LABEL = {"eps": "noise (eps)", "x0": "clean sample (x0)", "v": "velocity (v)"}
SAMPLER_COLOUR = {"ddim": BLUE, "ancestral": ORANGE}
SAMPLER_LABEL = {"ddim": "DDIM (no fresh noise)", "ancestral": "ancestral (fresh noise each step)"}
POINT_LABEL = {"moons": "Two moons", "rings": "Two rings", "gaussians": "Eight Gaussians", "checkerboard": "Checkerboard"}

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 6,
    "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight",
})


def save(fig, out, name: str) -> str:
    fig.savefig(out / name)
    plt.close(fig)
    return name


def band(ax, xs, stats: list[dict], colour: str, label: str, marker: str = "o") -> None:
    """Mean line with a min-max band over seeds. ``stats`` is one summary per x position."""
    ax.fill_between(xs, [s["min"] for s in stats], [s["max"] for s in stats], color=colour, alpha=0.18, linewidth=0)
    ax.plot(xs, [s["mean"] for s in stats], color=colour, marker=marker, label=label, markeredgecolor="white", markeredgewidth=1)


def image_grid(ax, images, columns: int, title: str = "") -> None:
    """Draw ``[N, 64]`` (or ``[N, 1, 8, 8]``) digits as one tiled greyscale image, dark ink on white."""
    import torch

    x = torch.as_tensor(images, dtype=torch.float32).reshape(-1, 8, 8)
    rows = (len(x) + columns - 1) // columns
    canvas = torch.full((rows * 9 + 1, columns * 9 + 1), -1.0)
    for i, img in enumerate(x):
        r, c = divmod(i, columns)
        canvas[r * 9 + 1: r * 9 + 9, c * 9 + 1: c * 9 + 9] = img
    ax.imshow(-canvas.numpy(), cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
