"""Per-class size of the raw meshes, before normalize() rescales them: does absolute scale carry class information?"""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from shapes.manifest import read_manifest
from shapes.pointcloud import center_radius, load_mesh


def raw_stats(path: Path) -> tuple[float, float]:
    mesh = load_mesh(path)
    # the same helper normalize() uses, so this is exactly the number it divides away
    _, radius = center_radius(mesh)
    lo, hi = mesh.bounds
    # modelnet is z-up, so z extent is height; a ratio to radius survives normalization, so it says how much is shape vs. size
    return radius, float((hi - lo)[2])


def balanced_accuracy(x: np.ndarray, y: np.ndarray, cut: float, above: int) -> float:
    pred = np.where(x > cut, above, 1 - above)
    # mean of the two recalls, so chance is 0.5 even when the classes have different counts
    return float(np.mean([(pred[y == c] == c).mean() for c in (0, 1)]))


def best_cut(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    # midpoints between neighboring sorted values are the only cuts that can change a prediction
    xs = np.unique(x)
    cuts = (xs[:-1] + xs[1:]) / 2
    # both directions: which class sits above the cut is part of what's learned
    return max(((c, a) for c in cuts for a in (0, 1)), key=lambda ca: balanced_accuracy(x, y, *ca))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("MODELNET_ROOT"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data"))
    parser.add_argument("--pair", nargs=2, default=["night_stand", "dresser"], metavar=("A", "B"))
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("set --data-root or the MODELNET_ROOT environment variable")

    rows, classes = read_manifest(args.manifest_dir)
    # fail now on a typo, not after loading every mesh
    if unknown := set(args.pair) - set(classes):
        parser.error(f"unknown class {sorted(unknown)}; choose from {classes}")

    # (split, class) -> list of (radius, height); test is never loaded: this is a design diagnostic, and looking at test would leak into the choice of experiment
    stats = defaultdict(list)
    for row in rows:
        if row.split == "train" or (row.split == "val" and row.class_name in args.pair):
            stats[row.split, row.class_name].append(raw_stats(args.data_root.expanduser() / row.relpath))

    print(f"{'class':12s} {'n':>4s} {'radius p10':>11s} {'median':>9s} {'p90':>9s}  {'height/radius median':>20s}")
    for name in classes:
        r, h = np.array(stats["train", name]).T
        # percentiles, not mean and sd: cad units can differ by 1000x between sources, so a few files would swamp a mean
        p10, p50, p90 = np.percentile(r, [10, 50, 90])
        print(f"{name:12s} {len(r):4d} {p10:11.3g} {p50:9.3g} {p90:9.3g}  {np.median(h / r):20.3f}")

    a, b = args.pair
    print(f"\nbest single cut, {a} (0) vs {b} (1): chosen on train, scored on train and val (balanced accuracy, chance 0.5)")
    data = {}
    for split in ("train", "val"):
        ra, ha = np.array(stats[split, a]).T
        rb, hb = np.array(stats[split, b]).T
        # log radius: a cut on log is the same cut on radius, but the printed value reads as a ratio, which suits mixed units
        data[split] = {"log radius": np.log(np.concatenate([ra, rb])),
                       "height/radius": np.concatenate([ha / ra, hb / rb]),
                       "y": np.concatenate([np.zeros(len(ra), int), np.ones(len(rb), int)])}
    print(f"  n: train {len(data['train']['y'])}, val {len(data['val']['y'])}")
    for feature in ("log radius", "height/radius"):
        cut, above = best_cut(data["train"][feature], data["train"]["y"])
        scores = [balanced_accuracy(data[s][feature], data[s]["y"], cut, above) for s in ("train", "val")]
        shown = f"radius {np.exp(cut):.3g}" if feature == "log radius" else f"{cut:.3f}"
        print(f"  {feature:14s} cut {shown:>13s}, {(b if above else a)} above   train {scores[0]:.3f}   val {scores[1]:.3f}")


if __name__ == "__main__":
    main()
