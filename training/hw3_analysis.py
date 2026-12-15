"""Failure analysis for hw3: re-evaluate each `real` model with its scale input replaced, and look at raw sizes.

No retraining. For every runs/hw3/real-s<seed>/pointnet.pt, val and test are scored three ways:
  true      the scale feature the model was trained with (must reproduce the run's saved confusion matrices)
  median    every object gets 0, the train median of the feature; the scale term (scale_weight x 0) vanishes, so this is
            the same network with scale switched off. caveat: the batch norm after head[0] learned its statistics with
            the scale term present, so part of any change can come from that shift rather than from lost size information
  shuffled  the true features permuted across objects, averaged over N_SHUFFLES permutations: realistic values, detached
            from their objects; no batch norm caveat, since the values have the trained distribution
Then the saved error directions of every run in --seeds are listed, raw radii of the four classes involved are compared across
splits, and the radius extremes are named.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from shapes.manifest import read_manifest
from shapes.model import MODELS
from shapes.pointcloud import load_points
from shapes.scale import QuantileNormal, load_radii, radii_for

# the same batch size train.py evaluates with, so batch norm in eval mode sees identical batches and the "true" pass can match exactly
EVAL_BATCH_SIZE = 256
# one permutation is a single noisy draw; the mean over many is the expected effect of detaching scale from objects
N_SHUFFLES = 20
PAIRS = {"pair": ("night_stand", "dresser"), "table_desk": ("table", "desk")}
SPLITS = ("val", "test")


def predict(model: torch.nn.Module, points: torch.Tensor, scale: torch.Tensor) -> np.ndarray:
    out = []
    # inference_mode: no autograd bookkeeping at all; nothing here is trained
    with torch.inference_mode():
        for i in range(0, len(points), EVAL_BATCH_SIZE):
            out.append(model(points[i:i + EVAL_BATCH_SIZE], scale[i:i + EVAL_BATCH_SIZE]).argmax(1).cpu())
    return torch.cat(out).numpy()


def error_counts(cm: np.ndarray, classes: list[str]) -> dict:
    counts = {}
    for name, (a, b) in PAIRS.items():
        i, j = classes.index(a), classes.index(b)
        # rows are true classes, columns predicted (train.py's layout); both directions kept, since the direction is the evidence
        counts[f"{a}->{b}"], counts[f"{b}->{a}"] = int(cm[i, j]), int(cm[j, i])
        counts[name] = int(cm[i, j] + cm[j, i])
    counts["errors"] = int(cm.sum() - np.trace(cm))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("runs/hw3"))
    # seeds 0-3, the runs this analysis was written for and reported on; runs/hw3 also holds the follow-up (4-19),
    # and without this a rerun would analyze all of them and overwrite results/hw3_analysis.json with a different scope
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--points-dir", type=Path, default=Path("data/points"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/hw3_analysis.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    radius_by_id = load_radii(args.points_dir / "scales.npz")
    data = {}
    for split in SPLITS:
        with np.load(args.points_dir / f"{split}.npz") as d:
            ids = d["ids"]
        X, y = load_points(args.points_dir / f"{split}.npz")
        # moved once, up front, as in train.py: nothing is cast or copied inside the loops
        data[split] = {"ids": ids, "y": y, "points": torch.from_numpy(X).to(device),
                       "log_r": np.log(radii_for(ids, radius_by_id))}

    runs = [args.root / f"real-s{s}" / "pointnet.pt" for s in args.seeds]
    if missing := [p for p in runs if not p.exists()]:
        sys.exit(f"missing checkpoints: {', '.join(str(p) for p in missing)}")
    report = {"runs": {}}
    print("scale replaced at evaluation; 'flips' = predictions that differ from the true-scale pass")
    print(f"shuffled rows are means over {N_SHUFFLES} permutations; [min-max] of table/desk errors beside them")
    print(f"{'run':8s} {'split':5s} {'variant':8s} {'flips':>6s} {'errors':>6s} {'ns->dr':>6s} {'dr->ns':>6s} "
          f"{'tbl->dsk':>8s} {'dsk->tbl':>8s}")
    for path in runs:
        # loaded to cpu first: the fitted scale map is read with .numpy(), which a cuda tensor would refuse; the model moves after
        ckpt = torch.load(path, map_location="cpu")
        if ckpt["config"].get("scale") != "real":
            sys.exit(f"{path}: config says scale={ckpt['config'].get('scale')}, expected real")
        classes = ckpt["classes"]
        model = MODELS[ckpt["arch"]](**ckpt["model_kwargs"])
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()
        # the checkpoint's own fitted map, not a refit: the feature must be exactly what this model was trained on
        st = ckpt["scale_transform"]
        transform = QuantileNormal(st["values"].numpy(), st["probs"].numpy())
        saved = json.loads((path.parent / "pointnet.json").read_text())
        seed = ckpt["config"]["seed"]
        name = path.parent.name
        report["runs"][name] = {}

        for split in SPLITS:
            d = data[split]
            true_feat = transform(d["log_r"])
            labels = list(range(len(classes)))
            preds = {}
            report["runs"][name][split] = {}
            for v in ("true", "median"):
                feat = true_feat if v == "true" else np.zeros_like(true_feat)
                preds[v] = predict(model, d["points"], torch.from_numpy(feat[:, None]).to(device))
                row = error_counts(confusion_matrix(d["y"], preds[v], labels=labels), classes)
                row["flips"] = int((preds[v] != preds["true"]).sum())
                report["runs"][name][split][v] = row
                print(f"{name:8s} {split:5s} {v:8s} {row['flips']:6d} {row['errors']:6d} {row['night_stand->dresser']:6d} "
                      f"{row['dresser->night_stand']:6d} {row['table->desk']:8d} {row['desk->table']:8d}")
            # its own generator per run and split: reproducible, and independent of the training shuffles ([seed, 1])
            rng = np.random.default_rng([seed, 2, SPLITS.index(split)])
            draws = []
            for _ in range(N_SHUFFLES):
                p = predict(model, d["points"], torch.from_numpy(rng.permutation(true_feat)[:, None]).to(device))
                draws.append(error_counts(confusion_matrix(d["y"], p, labels=labels), classes)
                             | {"flips": int((p != preds["true"]).sum())})
            mean = {k: float(np.mean([r[k] for r in draws])) for k in draws[0]}
            td = [r["table_desk"] for r in draws]
            report["runs"][name][split]["shuffled"] = mean | {"table_desk_min": min(td), "table_desk_max": max(td)}
            print(f"{name:8s} {split:5s} {'shuffled':8s} {mean['flips']:6.1f} {mean['errors']:6.1f} "
                  f"{mean['night_stand->dresser']:6.1f} {mean['dresser->night_stand']:6.1f} {mean['table->desk']:8.1f} "
                  f"{mean['desk->table']:8.1f}  [{min(td)}-{max(td)}]")
            # the true pass must reproduce what train.py saved; if not, the features or the model differ from training
            saved_cm = np.array(saved["val_confusion_matrix" if split == "val" else "confusion_matrix"])
            true_cm = confusion_matrix(d["y"], preds["true"], labels=list(range(len(classes))))
            if not np.array_equal(true_cm, saved_cm):
                print(f"  WARNING {name} {split}: true-scale pass differs from the saved confusion matrix "
                      f"({int(np.abs(true_cm - saved_cm).sum()) // 2} objects); investigate before using these rows")
            # for the objects the true pass gets wrong in table/desk, where do their scale features sit?
            ti, di = classes.index("table"), classes.index("desk")
            tables = d["y"] == ti
            wrong = tables & (preds["true"] == di)
            right = tables & (preds["true"] == ti)
            # both groups must be non-empty: the median of nothing is nan, with a warning
            if wrong.any() and right.any():
                report["runs"][name][split]["table_feature_median"] = {
                    "called_desk": float(np.median(true_feat[wrong])), "called_table": float(np.median(true_feat[right]))}
                print(f"  {split} tables called desk: {int(wrong.sum())}, median scale feature "
                      f"{np.median(true_feat[wrong]):+.2f} vs {np.median(true_feat[right]):+.2f} for tables called table")

    # error directions for every run in --seeds, from the saved confusion matrices (no model needed): is real's spike one-way?
    print("\nsaved error directions, all runs (val | test)")
    print(f"{'run':12s} {'ns->dr':>6s} {'dr->ns':>6s} {'tbl->dsk':>8s} {'dsk->tbl':>8s} | "
          f"{'ns->dr':>6s} {'dr->ns':>6s} {'tbl->dsk':>8s} {'dsk->tbl':>8s}")
    report["saved_directions"] = {}
    for jpath in [args.root / f"{c}-s{s}" / "pointnet.json" for c in ("none", "real", "shuffled") for s in args.seeds]:
        r = json.loads(jpath.read_text())
        v = error_counts(np.array(r["val_confusion_matrix"]), r["classes"])
        t = error_counts(np.array(r["confusion_matrix"]), r["classes"])
        report["saved_directions"][jpath.parent.name] = {"val": v, "test": t}
        print(f"{jpath.parent.name:12s} {v['night_stand->dresser']:6d} {v['dresser->night_stand']:6d} {v['table->desk']:8d} "
              f"{v['desk->table']:8d} | {t['night_stand->dresser']:6d} {t['dresser->night_stand']:6d} {t['table->desk']:8d} "
              f"{t['desk->table']:8d}")

    # raw radii by class and split: is the test set sized like train for the classes involved? (train shown for reference)
    rows, classes = read_manifest(args.manifest_dir)
    print("\nraw radius by class and split (p10 / median / p90; n)")
    report["radius"] = {}
    for cls in ("table", "desk", "night_stand", "dresser"):
        line = f"  {cls:11s}"
        for split in ("train", "val", "test"):
            r = np.array([radius_by_id[x.id] for x in rows if x.class_name == cls and x.split == split])
            p10, p50, p90 = np.percentile(r, [10, 50, 90])
            report["radius"][f"{cls}/{split}"] = {"n": len(r), "p10": p10, "median": p50, "p90": p90}
            line += f"  {split} {p10:6.3g} / {p50:6.3g} / {p90:6.3g} ({len(r)})"
        print(line)

    # the extremes behind "units differ by over a million times": which objects, and which split they're in
    by_radius = sorted(rows, key=lambda x: radius_by_id[x.id])
    report["extremes"] = {}
    for label, picks in (("smallest", by_radius[:3]), ("largest", by_radius[-3:][::-1])):
        report["extremes"][label] = [{"id": x.id, "class": x.class_name, "split": x.split, "radius": radius_by_id[x.id]}
                                     for x in picks]
        print(f"\n{label} radii: " + "; ".join(f"{x.id} ({x.class_name}, {x.split}) {radius_by_id[x.id]:.3g}" for x in picks))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()