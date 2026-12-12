"""Figures. Each one reads measurements from the store and computes nothing but layout."""
from __future__ import annotations

from pathlib import Path

from diffusion.data import POINT_SETS
from diffusion.process import SCHEDULES, TARGETS
from diffusion.report.style import (AQUA, BLUE, INK, MUTED, ORANGE, POINT_LABEL, REFERENCE, SAMPLER_COLOUR, SAMPLER_LABEL,
                                    TARGET_COLOUR, TARGET_LABEL, band, image_grid, plt, save)
from diffusion.store import Store


def digit_samples(store: Store, out: Path) -> str:
    g = store.get("samples", "digit_grids")
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.6))
    for ax, key, title in zip(axes, ("real", "guidance_1", "guidance_3"),
                              ("Real digits (held out)", "Generated", "Generated, guidance scale 3")):
        image_grid(ax, g[key], columns=10, title=title)
    fig.suptitle("8x8 handwritten digits: each column is one class, 0 to 9", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig1_digit_samples.png")


def point_clouds(store: Store, out: Path) -> str:
    clouds = store.get("samples", "point_clouds")
    rows = (("true", "True samples"), ("generated", "Generated: ancestral, 200 steps"), ("ddim10", "Generated: DDIM, 10 steps"))
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.4))
    for r, (key, label) in enumerate(rows):
        for c, dataset in enumerate(POINT_SETS):
            ax = axes[r, c]
            pts = clouds[dataset][key]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=1.2, color=INK if key == "true" else BLUE, linewidths=0)
            ax.set(xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), aspect="equal", xticks=[], yticks=[])
            ax.grid(False)
            if r == 0:
                ax.set_title(POINT_LABEL[dataset])
            if c == 0:
                ax.set_ylabel(label, color=INK)
    fig.tight_layout()
    return save(fig, out, "fig2_point_sets.png")


def samplers(store: Store, out: Path) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    reference = store.get("reference", "digits")
    for name in ("ddim", "ancestral"):
        rows = store.get("samplers_digits", name)
        xs = [r["steps"] for r in rows]
        band(axes[0], xs, [r["class_accuracy"] for r in rows], SAMPLER_COLOUR[name], SAMPLER_LABEL[name])
        band(axes[1], xs, [r["frechet"] for r in rows], SAMPLER_COLOUR[name], SAMPLER_LABEL[name])
        per_set = [store.get("samplers_points", d)[name] for d in POINT_SETS]
        mean = [sum(p[i]["mmd"]["mean"] for p in per_set) / len(per_set) for i in range(len(xs))]
        axes[2].plot(xs, mean, color=SAMPLER_COLOUR[name], marker="o", markeredgecolor="white", label=SAMPLER_LABEL[name])
    axes[0].axhline(reference["class_accuracy"], color=REFERENCE, linestyle=":", label="real digits")
    axes[1].axhline(reference["frechet"], color=REFERENCE, linestyle=":", label="real digits")
    axes[0].set(title="Digits: judged as the requested class", ylabel="share of samples", ylim=(0.9, 1.005))
    axes[1].set(title="Digits: Frechet distance to real (lower is better)", ylim=(0, None))
    axes[2].set(title="Point sets: MMD to true samples (lower is better)", yscale="log")
    for ax in axes:
        ax.set(xscale="log", xlabel="sampling steps")
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.minorticks_off()
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("How many sampling steps are enough", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig3_samplers.png")


def guidance(store: Store, out: Path) -> str:
    rows = store.get("guidance", "digits")
    reference = store.get("reference", "digits")
    xs = [r["scale"] for r in rows]
    panels = (("class_accuracy", "Judged as the requested class", True), ("diversity_ratio", "Variation within a class, relative to real", True),
              ("frechet", "Frechet distance to real (lower is better)", False))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (key, title, has_reference) in zip(axes, panels):
        band(ax, xs, [r[key] for r in rows], BLUE, "generated")
        ax.axhline(reference[key], color=REFERENCE, linestyle=":", label="real digits")
        ax.set(title=title, xlabel="guidance scale")
        ax.set_xticks(xs, [f"{x:g}" for x in xs])
    axes[0].set_ylim(0, 1.03)
    axes[1].set_ylim(0, 1.4)
    axes[2].set_ylim(0, None)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Classifier-free guidance (0 ignores the label, 1 is the plain conditional model): more recognisable, less varied", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig4_guidance.png")


def targets(store: Store, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    width = 0.26
    for ax, key, title in ((axes[0], "class_accuracy", "Judged as the requested class"),
                           (axes[1], "frechet", "Frechet distance to real (lower is better)")):
        for i, target in enumerate(TARGETS):
            for s, schedule in enumerate(SCHEDULES):
                stats = store.get("targets", f"{target}-{schedule}")[key]
                x = s + (i - 1) * width
                ax.bar(x, stats["mean"], width * 0.9, color=TARGET_COLOUR[target], label=TARGET_LABEL[target] if s == 0 else None)
                ax.plot([x, x], [stats["min"], stats["max"]], color=INK, linewidth=1)
                label = f"{100 * stats['mean']:.0f}" if key == "class_accuracy" else f"{stats['mean']:.0f}"
                ax.annotate(label, (x, stats["max"]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=MUTED)
        ax.set_xticks(range(len(SCHEDULES)), [f"{s} schedule" for s in SCHEDULES])
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].set_ylim(0, 1.1)
    axes[0].legend(title="network predicts", fontsize=8, title_fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.suptitle("Prediction target and noise schedule: bars are the mean of three seeds, lines their range", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig5_targets.png")


def memorisation(store: Store, out: Path) -> str:
    sizes = sorted(store.experiment("data_size").values(), key=lambda r: r["train_size"])
    pairs = store.get("samples", "nearest_pairs")
    fig = plt.figure(figsize=(13, 3.9))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.25, 1.25])
    ax = fig.add_subplot(grid[:, 0])
    xs = range(len(sizes))
    ax.bar(xs, [r["close_copies"]["mean"] for r in sizes], 0.6, color=BLUE)
    for x, r in zip(xs, sizes):
        ax.plot([x, x], [r["close_copies"]["min"], r["close_copies"]["max"]], color=INK, linewidth=1)
        ax.annotate(f"{100 * r['close_copies']['mean']:.0f}%", (x, r["close_copies"]["max"]), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8, color=MUTED)
    ax.axhline(0.05, color=REFERENCE, linestyle=":", label="what fresh real digits score (5%)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xticks(list(xs), [str(r["train_size"]) for r in sizes])
    ax.set(title="Samples unusually close to a training digit", xlabel="digits in the training set", ylim=(0, 1.08))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    for column, setting in enumerate(("frac0.05", "eps-cosine"), start=1):
        p = pairs[setting]
        top, bottom = fig.add_subplot(grid[0, column]), fig.add_subplot(grid[1, column])
        image_grid(top, p["generated"], columns=10, title=f"Trained on {p['train_size']} digits: generated")
        image_grid(bottom, p["nearest"], columns=10, title="closest training digit to each")
    fig.suptitle("With little data the model reproduces its training set", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig6_memorisation.png")


def error_by_noise(store: Store, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for target in TARGETS:
        d = store.get("error_by_noise", target)
        band(ax, [1 - s for s in d["signal_share"]], d["x0_error"], TARGET_COLOUR[target], TARGET_LABEL[target])
    ax.set(yscale="log", xlabel="share of the input that is noise (1 - alpha_bar)", ylabel="squared error of the recovered digit",
           title="Recovering the clean digit, by how noisy the input is")
    ax.legend(title="network predicts", fontsize=8, title_fontsize=8)
    fig.tight_layout()
    return save(fig, out, "fig7_error_by_noise.png")


FIGURES = [digit_samples, point_clouds, samplers, guidance, targets, memorisation, error_by_noise]
_UNUSED = (AQUA, ORANGE)        # palette slots kept importable for new figures
