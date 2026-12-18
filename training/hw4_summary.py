"""HW4: apply the pre-written comparison rule (results/hw4_rule.md) to PointNet, DGCNN k=20 and DGCNN k=1, seeds 0-2.

Reads run results only (no model is loaded or re-run) and writes results/hw4_summary.json.
Run from the repo root after all nine runs exist:  uv run python training/hw4_summary.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

# where each model's per-seed results live; pointnet's are hw3's "none" runs, not retrained
RUNS = {
    "pointnet": ("runs/hw3/none-s{seed}/pointnet.json", "pointnet"),
    "dgcnn": ("runs/hw4/dgcnn-s{seed}/dgcnn.json", "dgcnn"),
    "dgcnn_k1": ("runs/hw4/dgcnn-k1-s{seed}/dgcnn.json", "dgcnn"),
}
LABELS = {"pointnet": "PointNet", "dgcnn": "DGCNN k=20", "dgcnn_k1": "DGCNN k=1"}
# addendum 2: the same three models trained with --augment; compared only with their own unaugmented runs
AUG_RUNS = {
    "pointnet": "runs/hw4/pointnet-aug-s{seed}/pointnet.json",
    "dgcnn": "runs/hw4/dgcnn-aug-s{seed}/dgcnn.json",
    "dgcnn_k1": "runs/hw4/dgcnn-k1-aug-s{seed}/dgcnn.json",
}


def load_run(key: str, seed: int, augmented: bool = False) -> dict:
    pattern, arch = RUNS[key]
    path = Path((AUG_RUNS[key] if augmented else pattern).format(seed=seed))
    if not path.exists():
        raise SystemExit(f"missing {path}: run all nine before summarizing (the rule needs every seed)")
    r = json.loads(path.read_text())
    # each file must be the run its folder claims; a misplaced file would silently swap a model or seed
    if r["model"] != arch or r["config"]["seed"] != seed:
        raise SystemExit(f"{path} holds model {r['model']!r}, seed {r['config']['seed']}; expected {arch!r}, seed {seed}")
    # k is stored only when given (train.py), so its absence means the class default, 20
    k = r["model_kwargs"].get("k", 20 if arch == "dgcnn" else None)
    if (key == "dgcnn" and k != 20) or (key == "dgcnn_k1" and k != 1):
        raise SystemExit(f"{path} was trained with k={k}")
    if key == "pointnet" and r["config"].get("scale", "none") != "none":
        raise SystemExit(f"{path} is a {r['config']['scale']!r} scale run, not the baseline")
    # runs from before the flag have no "augment" key: they were all unaugmented
    if r["config"].get("augment", False) != augmented:
        raise SystemExit(f"{path}: augment is {r['config'].get('augment', False)}, expected {augmented}")
    return r


def describe(r: dict) -> dict:
    classes = r["classes"]
    ix = {c: i for i, c in enumerate(classes)}
    # rows are true classes, columns predicted (train.py)
    cm = np.array(r["confusion_matrix"])
    recall = cm.diagonal() / cm.sum(axis=1)
    seconds = [h["seconds"] for h in r["history"] if "seconds" in h]
    return {
        "val_accuracy": r["val"]["accuracy"],
        "test_accuracy": r["test"]["accuracy"],
        "test_macro_f1": r["test"]["macro_f1"],
        "test_balanced_accuracy": r["test"]["balanced_accuracy"],
        "test_table_to_desk": int(cm[ix["table"], ix["desk"]]),
        "test_desk_to_table": int(cm[ix["desk"], ix["table"]]),
        "test_ns_dr": int(cm[ix["night_stand"], ix["dresser"]] + cm[ix["dresser"], ix["night_stand"]]),
        "test_recall": dict(zip(classes, recall.round(4).tolist(), strict=True)),
        "best_epoch": r["config"]["best_epoch"],
        "epochs_ran": len(r["history"]),
        "seconds_per_epoch": round(float(np.mean(seconds)), 1) if seconds else None,
        "n_parameters": r["n_parameters"],
    }


def range_verdict(new: list[float], base: list[float]) -> str:
    # the rule's val test: outside every baseline seed, or no detectable difference
    # rounded: accuracies are whole objects over 599, and a float mean of equal values can land a hair below them
    mean, hi, lo = (round(float(v), 10) for v in (np.mean(new), max(base), min(base)))
    if mean > hi:
        return "better"
    if mean < lo:
        return "worse"
    return "no detectable difference"


def fewer_every_seed(new: list[int], base: list[int]) -> bool:
    # strictly fewer in each seed; a tie is not a win
    return all(n < b for n, b in zip(new, base, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--augmented", action="store_true",
                        help="addendum 2: compare each model's augmented runs with its unaugmented ones")
    args = parser.parse_args()
    if args.augmented:
        augmented_summary(args.seeds)
        return
    seeds = args.seeds
    if seeds != [0, 1, 2]:
        print("note: the rule is written for seeds 0, 1, 2; other seeds are description only")

    d = {key: [describe(load_run(key, s)) for s in seeds] for key in RUNS}
    col = lambda key, field: [run[field] for run in d[key]]

    print(f"{'model':<12} {'seed':>4} {'val acc':>8} {'test acc':>8} {'macro-F1':>8} {'tbl->dsk':>8} {'dsk->tbl':>8} "
          f"{'ns<->dr':>7} {'best/ran':>8} {'s/epoch':>7}")
    for key in RUNS:
        for s, run in zip(seeds, d[key], strict=True):
            print(f"{LABELS[key]:<12} {s:>4} {run['val_accuracy']:>8.4f} {run['test_accuracy']:>8.4f} "
                  f"{run['test_macro_f1']:>8.3f} {run['test_table_to_desk']:>8} {run['test_desk_to_table']:>8} "
                  f"{run['test_ns_dr']:>7} {run['best_epoch']:>3}/{run['epochs_ran']:<4} {run['seconds_per_epoch'] or '-':>7}")
    print()
    for key in RUNS:
        td = [a + b for a, b in zip(col(key, "test_table_to_desk"), col(key, "test_desk_to_table"), strict=True)]
        print(f"{LABELS[key]:<12} mean: val {np.mean(col(key, 'val_accuracy')):.4f}, test {np.mean(col(key, 'test_accuracy')):.4f}, "
              f"macro-F1 {np.mean(col(key, 'test_macro_f1')):.3f}, table<->desk {np.mean(td):.1f} {td}, "
              f"params {d[key][0]['n_parameters']:,}")

    table_desk = {key: [a + b for a, b in zip(col(key, "test_table_to_desk"), col(key, "test_desk_to_table"), strict=True)]
                  for key in RUNS}
    val = {key: col(key, "val_accuracy") for key in RUNS}
    q1 = range_verdict(val["dgcnn"], val["pointnet"])
    q2 = fewer_every_seed(table_desk["dgcnn"], table_desk["pointnet"])
    q3_test = fewer_every_seed(table_desk["dgcnn"], table_desk["dgcnn_k1"])
    q3_val = range_verdict(val["dgcnn"], val["dgcnn_k1"])
    # not one of the rule's questions, but needed to place the result in the addendum's reading table
    k1_vs_pointnet = fewer_every_seed(table_desk["dgcnn_k1"], table_desk["pointnet"])

    print("\nRULE (results/hw4_rule.md)")
    print(f"  Q1 val, DGCNN k=20 vs PointNet: {q1}")
    print(f"  Q2 test table<->desk, k=20 fewer than PointNet in every seed: {'SUPPORTED' if q2 else 'NOT SUPPORTED'}")
    print(f"  Q3 test table<->desk, k=20 fewer than k=1 in every seed: {'SUPPORTED' if q3_test else 'NOT SUPPORTED'}")
    print(f"  Q3 val, k=20 vs k=1: {q3_val}")

    # the addendum's reading table, judged on the hypothesis metric (test table<->desk, every seed); this mapping of
    # "better" to that metric was written into this script before any result was summarized
    if q2 and q3_test:
        reading = "k=20 better than both PointNet and k=1 -> support for neighborhoods"
    elif q2 and k1_vs_pointnet and not q3_test:
        reading = "k=20 and k=1 both better than PointNet, not each other -> gain from the rest of DGCNN, not neighborhoods"
    elif not q2 and not k1_vs_pointnet:
        reading = "neither DGCNN beats PointNet in every seed -> no detectable benefit"
    else:
        reading = "another pattern: report as it came out, no story fitted afterwards"
    print(f"  Reading (on table<->desk): {reading}")

    # app checkpoint: highest val accuracy among k=20 seeds, ties to the lowest seed (rule); never test
    best = max(range(len(seeds)), key=lambda i: (val["dgcnn"][i], -seeds[i]))
    app_seed = seeds[best]
    print(f"\nAPP CHECKPOINT: DGCNN k=20 seed {app_seed} (val accuracy {val['dgcnn'][best]:.4f})")
    print(f"  cp runs/hw4/dgcnn-s{app_seed}/dgcnn.pt backend/model/dgcnn.pt")

    out = Path("results/hw4_summary.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "seeds": seeds,
        "runs": {key: dict(zip((f"s{s}" for s in seeds), d[key], strict=True)) for key in RUNS},
        "rule": {"q1_val_dgcnn_vs_pointnet": q1, "q2_table_desk_fewer_than_pointnet_every_seed": q2,
                 "q3_table_desk_fewer_than_k1_every_seed": q3_test, "q3_val_dgcnn_vs_k1": q3_val,
                 "k1_table_desk_fewer_than_pointnet_every_seed": k1_vs_pointnet, "reading": reading},
        "app_checkpoint_seed": app_seed,
    }, indent=2))
    print(f"\nwrote {out}")


def augmented_summary(seeds: list[int]) -> None:
    """addendum 2 (q4): each model with --augment against its own unaugmented runs; writes a separate file."""
    out = {"seeds": seeds, "models": {}}
    print(f"{'model':<12} {'aug':>4} {'seed':>4} {'val acc':>8} {'test acc':>8} {'macro-F1':>8} {'tbl<->dsk':>9} {'best/ran':>8}")
    for key in RUNS:
        plain = [describe(load_run(key, s)) for s in seeds]
        aug = [describe(load_run(key, s, augmented=True)) for s in seeds]
        for tag, runs in (("no", plain), ("yes", aug)):
            for s, r in zip(seeds, runs, strict=True):
                print(f"{LABELS[key]:<12} {tag:>4} {s:>4} {r['val_accuracy']:>8.4f} {r['test_accuracy']:>8.4f} "
                      f"{r['test_macro_f1']:>8.3f} {r['test_table_to_desk'] + r['test_desk_to_table']:>9} "
                      f"{r['best_epoch']:>3}/{r['epochs_ran']:<4}")
        td = lambda runs: [r["test_table_to_desk"] + r["test_desk_to_table"] for r in runs]
        val_v = range_verdict([r["val_accuracy"] for r in aug], [r["val_accuracy"] for r in plain])
        td_ok = fewer_every_seed(td(aug), td(plain))
        print(f"  {LABELS[key]}: Q4 val {val_v}; test table<->desk fewer in every seed: {'SUPPORTED' if td_ok else 'NOT SUPPORTED'}; "
              f"mean test acc {np.mean([r['test_accuracy'] for r in plain]):.4f} -> {np.mean([r['test_accuracy'] for r in aug]):.4f}\n")
        out["models"][key] = {"unaugmented": dict(zip((f"s{s}" for s in seeds), plain, strict=True)),
                              "augmented": dict(zip((f"s{s}" for s in seeds), aug, strict=True)),
                              "q4_val": val_v, "q4_table_desk_fewer_every_seed": td_ok}
    path = Path("results/hw4_augment_summary.json")
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
