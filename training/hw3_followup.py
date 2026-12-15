"""hw3 follow-up (exploratory, after the verdict): answer two questions written down before these runs, on new seeds only.

Q1 (table/desk spike): in each condition, how many runs have more than SPIKE test table->desk errors?
    SPIKE = 34, the highest any none or shuffled run reached in seeds 0-3. If real spikes clearly more often than both,
    "training with scale steers toward worse shape features" gains support; similar rates point to chance.
Q2 (target pair): mean val and test night_stand<->dresser errors per condition, and paired per-seed differences of real
    against none and against shuffled. Description only: no pass/fail.

Seeds 0-3 are excluded by default: they suggested Q1, so counting them again would test the idea on the data it came from.
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

CONDITIONS = ("none", "real", "shuffled")
RUN_NAME = re.compile(r"^(none|real|shuffled)-s(\d+)$")
# fixed before the follow-up runs (decisions doc, Dec 14): the max test table->desk of the 8 none/shuffled runs in seeds 0-3
SPIKE = 34


def cell(cm: list[list[int]], classes: list[str], true: str, pred: str) -> int:
    # rows are true classes, columns predicted (train.py's layout)
    return cm[classes.index(true)][classes.index(pred)]


def describe(values: list[float]) -> str:
    sd = statistics.stdev(values) if len(values) > 1 else float("nan")
    return f"mean {statistics.mean(values):6.2f}  sd {sd:5.2f}  range {min(values)}..{max(values)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("runs/hw3"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(4, 20)))
    parser.add_argument("--out", type=Path, default=Path("results/hw3_followup.json"))
    args = parser.parse_args()

    runs = {}
    for d in sorted(args.root.iterdir()):
        m = RUN_NAME.match(d.name)
        if not m or int(m.group(2)) not in args.seeds or not (d / "pointnet.json").exists():
            continue
        r = json.loads((d / "pointnet.json").read_text())
        # as in hw3_summary.py: the json records what actually ran, so a misfiled run fails here
        if r["config"].get("scale") != m.group(1) or r["config"]["seed"] != int(m.group(2)):
            sys.exit(f"{d.name}: json says scale={r['config'].get('scale')}, seed={r['config']['seed']}")
        runs[m.group(1), int(m.group(2))] = r
    # only seeds with all three conditions: Q2 compares conditions within a seed, and Q1 needs equal counts per condition
    # sorted, so the printed "first..last" range is right even if seeds were given out of order
    seeds = sorted(s for s in args.seeds if all((c, s) in runs for c in CONDITIONS))
    missing = sorted(set(args.seeds) - set(seeds))
    if not seeds:
        sys.exit(f"no requested seed has all three conditions under {args.root}")
    if missing:
        print(f"note: seeds {missing} are incomplete and left out; the questions were set for {len(args.seeds)} seeds")

    rows = {}
    for (c, s), r in runs.items():
        if s not in seeds:
            continue
        k = r["classes"]
        vcm, tcm = r["val_confusion_matrix"], r["confusion_matrix"]
        rows[c, s] = {
            "val_pair": cell(vcm, k, "night_stand", "dresser") + cell(vcm, k, "dresser", "night_stand"),
            "test_pair": cell(tcm, k, "night_stand", "dresser") + cell(tcm, k, "dresser", "night_stand"),
            "test_table_to_desk": cell(tcm, k, "table", "desk"),
            "test_desk_to_table": cell(tcm, k, "desk", "table"),
            "test_accuracy": r["test"]["accuracy"], "val_accuracy": r["val"]["accuracy"],
        }

    print(f"follow-up on seeds {seeds[0]}..{seeds[-1]} ({len(seeds)} complete); exploratory, after the verdict")
    print(f"\nQ1: runs with test table->desk > {SPIKE}")
    q1 = {}
    for c in CONDITIONS:
        t2d = [rows[c, s]["test_table_to_desk"] for s in seeds]
        q1[c] = {"spikes": sum(v > SPIKE for v in t2d), "runs": len(seeds), "table_to_desk": t2d}
        print(f"  {c:9s} {q1[c]['spikes']:2d} of {len(seeds)}   table->desk {describe(t2d)}   values {t2d}")

    print("\nQ2: night_stand<->dresser errors (description only)")
    q2 = {}
    for split in ("val", "test"):
        key = f"{split}_pair"
        for c in CONDITIONS:
            vals = [rows[c, s][key] for s in seeds]
            q2[f"{split}/{c}"] = vals
            print(f"  {split:4s} {c:9s} {describe(vals)}")
        for other in ("none", "shuffled"):
            diffs = [rows["real", s][key] - rows[other, s][key] for s in seeds]
            q2[f"{split}/real-{other}"] = diffs
            # counts of seeds where real is lower / equal / higher: the paired view, without pretending to a test
            lower, equal = sum(d < 0 for d in diffs), sum(d == 0 for d in diffs)
            print(f"  {split:4s} real - {other:8s} {describe(diffs)}   real lower in {lower}, equal in {equal}, "
                  f"higher in {len(diffs) - lower - equal} of {len(diffs)}")

    print("\nalso: mean test accuracy " + ", ".join(
        f"{c} {statistics.mean(rows[c, s]['test_accuracy'] for s in seeds):.4f}" for c in CONDITIONS))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seeds": seeds, "spike_threshold": SPIKE, "q1": q1, "q2": q2,
                                    "runs": {f"{c}-s{s}": v for (c, s), v in sorted(rows.items())}}, indent=2))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()