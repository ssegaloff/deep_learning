"""Write data/points/scales.npz: each object's raw radius (the size normalize() divides away), keyed by id."""

import argparse
import os
from pathlib import Path

import numpy as np

from shapes.manifest import read_manifest
from shapes.pointcloud import center_radius, load_mesh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("MODELNET_ROOT"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/points/scales.npz"))
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("set --data-root or the MODELNET_ROOT environment variable")
    root = args.data_root.expanduser()

    rows, _ = read_manifest(args.manifest_dir)
    # every split, test included: a model given scale needs it at test time too; nothing here is evaluated
    radius = np.empty(len(rows), dtype=np.float64)
    for i, row in enumerate(rows):
        _, radius[i] = center_radius(load_mesh(root / row.relpath))
        if (i + 1) % 500 == 0:
            print(f"measured {i + 1}/{len(rows)}")

    # a separate file, not a new key in {split}.npz: the points files stay byte-for-byte what the hw2 baseline trained on
    # ids, not row order, link the two files; train.py checks they match before using any radius
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, ids=np.array([r.id for r in rows]), radius=radius)
    print(f"{len(rows)} radii -> {args.out}  (min {radius.min():.3g}, median {np.median(radius):.3g}, max {radius.max():.3g})")


if __name__ == "__main__":
    main()
