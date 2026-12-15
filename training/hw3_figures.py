"""hw3 figures: architecture diagram, training curves for all runs, per-seed results. Static PNGs for the report and README."""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib

# no display on legion; Agg writes files only (as in plot.py)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

CONDITIONS = ("none", "real", "shuffled")
# categorical slots 1-3 of the dataviz reference palette, in fixed order; validated all-pairs on a white surface
# the same entity keeps the same color in every figure, and the hw3 addition in the diagram wears real's color
COLORS = {"none": "#257de0", "real": "#f47230", "shuffled": "#00b894"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
RUN_NAME = re.compile(r"^(none|real|shuffled)-s(\d+)$")
PREREGISTERED = range(0, 4)
# fixed before the follow-up (decisions doc 13.4); drawn as a reference line, not re-derived from the data
SPIKE = 34

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "text.color": INK, "legend.frameon": False,
})


def load_runs(root: Path) -> dict[tuple[str, int], dict]:
    runs = {}
    for d in sorted(root.iterdir()):
        m = RUN_NAME.match(d.name)
        if not m or not (d / "pointnet.json").exists():
            continue
        r = json.loads((d / "pointnet.json").read_text())
        # the json, not the folder name, says what ran; a misfiled run would put dots in the wrong column
        if r["config"].get("scale") != m.group(1) or r["config"]["seed"] != int(m.group(2)):
            sys.exit(f"{d.name}: json says scale={r['config'].get('scale')}, seed={r['config']['seed']}")
        runs[m.group(1), int(m.group(2))] = r
    return runs


def cell(cm: list[list[int]], classes: list[str], true: str, pred: str) -> int:
    return cm[classes.index(true)][classes.index(pred)]


def box(ax, x, y, w, h, text, edge=INK_2, face="#ffffff", bold=False, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", linewidth=1.5,
                                edgecolor=edge, facecolor=face, linestyle="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, start, end, color=INK_2):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, linewidth=1.5, color=color,
                                 shrinkA=0, shrinkB=0))


def architecture(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.9)
    ax.axis("off")
    accent = COLORS["real"]
    w, h, y = 1.25, 0.95, 2.2
    # the baseline path, left to right; numbers are model.py's layer widths
    stages = [
        "mesh\nsample 1,024 pts\nnormalize:\nrecenter, ÷ radius",
        "shared MLP\n3→64→64",
        "shared MLP\n64→64→128\n→1024",
        "max pool\nover points\n1024-d global",
        "FC 1024→512\nBN, ReLU",
        "FC 512→256\nBN, ReLU\ndropout 0.3",
        "FC 256→10\nlogits",
    ]
    xs = [0.15 + i * 1.55 for i in range(len(stages))]
    for x, text in zip(xs, stages):
        box(ax, x, y, w, h, text)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    ax.text(xs[1] + w / 2 + 0.78, y + h + 0.12, "per point, shared weights (kernel size 1)", fontsize=8, color=INK_2,
            ha="center")
    ax.text(xs[0], 3.72, "Baseline: vanilla PointNet (HW2; no T-Nets, no augmentation)", fontsize=10, fontweight="bold")

    # the hw3 addition: the radius normalize divides away, re-entering at the head's first layer
    yb = 0.35
    box(ax, xs[0], yb, w, h, "raw radius\n(the number\nnormalize\ndivides away)", edge=accent)
    box(ax, xs[1] + 0.35, yb, w + 0.45, h, "log, then rank →\nstandard normal\nquantile\n(fit on train only)", edge=accent)
    box(ax, xs[3], yb, w + 0.1, h, "× scale_weight\n(512×1,\nzero-initialized)", edge=accent)
    arrow(ax, (xs[0] + w / 2, y), (xs[0] + w / 2, yb + h), color=accent)
    arrow(ax, (xs[0] + w, yb + h / 2), (xs[1] + 0.35, yb + h / 2), color=accent)
    arrow(ax, (xs[1] + 0.35 + w + 0.45, yb + h / 2), (xs[3], yb + h / 2), color=accent)
    # joins the output of FC 1024→512, before its batch norm: the same as a Linear(1025, 512) on [global, scale]
    join_x = xs[4] + w / 2
    ax.plot([xs[3] + w + 0.1, join_x], [yb + h / 2, yb + h / 2], color=accent, linewidth=1.5)
    arrow(ax, (join_x, yb + h / 2), (join_x, y), color=accent)
    ax.text(join_x + 0.08, (yb + h + y) / 2 - 0.05, "+ added to the\nFC 1024→512 output\n(before its BN)",
            fontsize=8, color=INK, va="center")
    ax.text(xs[0] + 0.2, 0.09, "HW3 addition (real and shuffled conditions; shuffled permutes the feature across objects)",
            fontsize=8.5, color=INK)
    # legend swatch beside its text, so identity isn't carried by color alone (the text names it)
    ax.add_patch(FancyBboxPatch((xs[0], 0.04), 0.12, 0.12, boxstyle="square,pad=0", color=accent))
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def curves(runs: dict, seeds: list[int], out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey="row")
    for col, c in enumerate(CONDITIONS):
        for s in seeds:
            hist = runs[c, s]["history"]
            ep = [r["epoch"] for r in hist]
            # thin lines, one per run: the spread across seeds is the point, so no averaging over runs of different lengths
            axes[0, col].plot(ep, [r["train_loss"] for r in hist], color=COLORS[c], linewidth=1, alpha=0.45)
            axes[1, col].plot(ep, [r["val_loss"] for r in hist], color=COLORS[c], linewidth=1, alpha=0.45)
            best = runs[c, s]["config"]["best_epoch"]
            # the epoch early stopping kept, as a dot on the val curve: shows how widely the selected epoch varies
            axes[1, col].plot(best, hist[best - 1]["val_loss"], "o", markersize=4, color=COLORS[c],
                              markeredgecolor="#ffffff", markeredgewidth=0.8)
        axes[0, col].set_title(f"{c}  ({len(seeds)} runs)", fontsize=10, color=INK, loc="left")
        axes[1, col].set_xlabel("epoch")
    # log scale on val loss: one run spikes to ~1.2, which on a linear axis squeezes every other curve into the bottom third;
    # a log axis keeps all the data visible instead of clipping that point
    for ax in axes[1]:
        ax.set_yscale("log")
        # plain numbers at round losses, not matplotlib's "4 x 10^-1" log labels; minor ticks unlabeled
        ax.yaxis.set_major_locator(FixedLocator([0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.2]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    axes[0, 0].set_ylabel("train loss\n(running mean, dropout on)")
    axes[1, 0].set_ylabel("val loss, log scale\n(dot = epoch kept)")
    fig.suptitle("Training curves, seeds 0–19 (one line per run)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def results(runs: dict, seeds: list[int], out: Path) -> None:
    panels = [
        ("val night_stand↔dresser errors", lambda r: cell(r["val_confusion_matrix"], r["classes"], "night_stand", "dresser")
         + cell(r["val_confusion_matrix"], r["classes"], "dresser", "night_stand")),
        ("test night_stand↔dresser errors", lambda r: cell(r["confusion_matrix"], r["classes"], "night_stand", "dresser")
         + cell(r["confusion_matrix"], r["classes"], "dresser", "night_stand")),
        ("test table→desk errors", lambda r: cell(r["confusion_matrix"], r["classes"], "table", "desk")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (title, value) in zip(axes, panels):
        for i, c in enumerate(CONDITIONS):
            pre = [value(runs[c, s]) for s in seeds if s in PREREGISTERED]
            follow = [value(runs[c, s]) for s in seeds if s not in PREREGISTERED]
            # deterministic horizontal offsets, not random jitter: the figure redraws identically every time
            for group, xoff, filled in ((pre, -0.16, True), (follow, 0.12, False)):
                n = len(group)
                xs = [i + xoff + (k - (n - 1) / 2) * (0.16 / max(n, 1)) for k in range(n)]
                ax.scatter(xs, group, s=36, linewidths=1.5, zorder=3, edgecolors=COLORS[c],
                           facecolors=COLORS[c] if filled else "#ffffff")
            if follow:
                m = statistics.mean(follow)
                ax.plot([i + 0.02, i + 0.22], [m, m], color=INK, linewidth=2, zorder=4)
        if "table" in title:
            # named in the shared legend: beside the line it sat on data points, and in the title it was cut off on legion's font
            ax.axhline(SPIKE, color=INK_2, linewidth=1, linestyle="--", zorder=1)
        ax.set_xticks(range(len(CONDITIONS)), CONDITIONS)
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("errors per run (count)")
    legend = [
        Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor=INK_2, markeredgecolor=INK_2,
               label="seeds 0–3 (pre-registered experiment)"),
        Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor="#ffffff", markeredgecolor=INK_2,
               markeredgewidth=1.5, label="seeds 4–19 (follow-up, exploratory)"),
        Line2D([], [], color=INK, linewidth=2, label="mean, seeds 4–19"),
        Line2D([], [], color=INK_2, linewidth=1, linestyle="--", label=f"table→desk > {SPIKE}: spike (Q1)"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Per-run errors by condition", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/hw3"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    architecture(args.out_dir / "hw3_architecture.png")
    runs = load_runs(args.root)
    # only seeds with all three conditions, so every panel compares the same runs
    seeds = sorted({s for _, s in runs if all((c, s) in runs for c in CONDITIONS)})
    if not seeds:
        sys.exit(f"no seed under {args.root} has all three conditions")
    curves(runs, seeds, args.out_dir / "hw3_curves.png")
    results(runs, seeds, args.out_dir / "hw3_results.png")
    print(f"seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}); wrote hw3_architecture.png, hw3_curves.png, hw3_results.png "
          f"to {args.out_dir}")


if __name__ == "__main__":
    main()