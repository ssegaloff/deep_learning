"""HW4 failure analysis: which test tables does each of the nine runs call a desk?

Re-runs every checkpoint on the test set (no training), checks each against its saved confusion matrix, then counts,
per test table, how many runs call it a desk. A core of tables that nearly every run misses points at the data or the
labels; misses that differ from run to run point at training instability. Also lists the label-check sets.
Run from the repo root:  uv run python training/hw4_objects.py
"""

import json
from pathlib import Path

import numpy as np
import torch

from shapes.model import MODELS
from shapes.pointcloud import load_points

# same nine runs as hw4_summary.py, as (label, checkpoint, results json)
RUNS = [(f"{name}-s{s}", Path(ckpt.format(s=s)), Path(res.format(s=s)))
        for name, ckpt, res in [
            ("pointnet", "runs/hw3/none-s{s}/pointnet.pt", "runs/hw3/none-s{s}/pointnet.json"),
            ("dgcnn", "runs/hw4/dgcnn-s{s}/dgcnn.pt", "runs/hw4/dgcnn-s{s}/dgcnn.json"),
            ("dgcnn_k1", "runs/hw4/dgcnn-k1-s{s}/dgcnn.pt", "runs/hw4/dgcnn-k1-s{s}/dgcnn.json"),
        ] for s in (0, 1, 2)]
# small enough for dgcnn's edge features beside a training run on the same 12 GB gpu (~1–2 GB here, guess)
BATCH = 32
# the label check's first set (results/hw4_rule.md): the test tables this run calls desks
LABEL_CHECK_RUN = "pointnet-s0"


@torch.no_grad()
def predict(ckpt_path: Path, points: torch.Tensor, device: torch.device) -> np.ndarray:
    # weights_only (the default) refuses pickled code; the checkpoint holds only tensors, strings and numbers
    ckpt = torch.load(ckpt_path, map_location=device)
    model = MODELS[ckpt["arch"]](**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    # eval: dropout off, batch norm on its running averages, so batch size and order can't change a prediction
    model.eval()
    return torch.cat([model(points[i:i + BATCH]).argmax(1).cpu() for i in range(0, len(points), BATCH)]).numpy()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_path = Path("data/points/test.npz")
    pts, labels = load_points(test_path)
    # ids sit in the same file in the same order (as the backend reads them)
    with np.load(test_path) as d:
        ids = [str(i) for i in d["ids"]]
    classes = json.loads(Path("data/meta.json").read_text())["classes"]
    table, desk = classes.index("table"), classes.index("desk")
    points = torch.from_numpy(pts).to(device)

    preds = {}
    for name, ckpt, res in RUNS:
        p = predict(ckpt, points, device)
        # the re-run must reproduce what training saved; otherwise these counts describe some other model
        cm = np.zeros((len(classes), len(classes)), dtype=int)
        np.add.at(cm, (labels, p), 1)
        saved = np.array(json.loads(res.read_text())["confusion_matrix"])
        # a warning, not a stop: a different eval batch size can flip a near-tie on the gpu (float sums in another order)
        status = "reproduces saved confusion matrix" if np.array_equal(cm, saved) else \
            f"WARNING: differs from {res} in {int(np.abs(cm - saved).sum()) // 2} predictions"
        preds[name] = p
        print(f"{name}: {status}; table->desk {int(cm[table, desk])}")

    tables = [i for i, y in enumerate(labels) if y == table]
    # per test table: how many of the nine runs call it a desk
    called_desk = {ids[i]: [name for name in preds if preds[name][i] == desk] for i in tables}
    counts = np.array([len(v) for v in called_desk.values()])
    print(f"\n{len(tables)} test tables. Runs (of {len(RUNS)}) calling each a desk:")
    for c in range(len(RUNS) + 1):
        print(f"  {c} runs: {int((counts == c).sum())} tables")
    core = sorted(t for t, v in called_desk.items() if len(v) >= 7)
    never = [t for t, v in called_desk.items() if not v]
    print(f"\ncalled desk by at least 7 of 9 runs ({len(core)}): {' '.join(core)}")
    print(f"never called desk ({len(never)})")

    # per model family: do the spiky runs miss the core plus extras, or different tables altogether?
    for name in preds:
        missed = {ids[i] for i in tables if preds[name][i] == desk}
        print(f"  {name}: {len(missed)} called desk, {len(missed & set(core))} of them in the core")

    # label-check sets, as the rule defines them, in list (id) order
    first = [ids[i] for i in tables if preds[LABEL_CHECK_RUN][i] == desk]
    all_right = [ids[i] for i in tables if all(preds[n][i] == table for n in preds)]
    comparison = all_right[::3][:len(first)]
    print(f"\nLABEL CHECK set 1, tables {LABEL_CHECK_RUN} calls desk ({len(first)}): {' '.join(first)}")
    print(f"LABEL CHECK set 2, every third table all nine runs get right ({len(comparison)} of {len(all_right)}): "
          f"{' '.join(comparison)}")
    if len(comparison) < len(first):
        print("  note: fewer comparison tables than set 1 (not enough all-right tables); report both counts")

    out = Path("results/hw4_objects.json")
    out.write_text(json.dumps({
        "runs": [n for n, _, _ in RUNS],
        "test_tables": len(tables),
        "called_desk_by": called_desk,
        "count_histogram": {str(c): int((counts == c).sum()) for c in range(len(RUNS) + 1)},
        "core_at_least_7_of_9": core,
        "label_check_set1": first,
        "label_check_set2": comparison,
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
