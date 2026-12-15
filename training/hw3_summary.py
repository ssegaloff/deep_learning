"""Summarize hw3's runs on val and apply the decision rule agreed before running; test only with --show-test."""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

CONDITIONS = ("none", "real", "shuffled")
RUN_NAME = re.compile(r"^(none|real|shuffled)-s(\d+)$")
PAIR = ("night_stand", "dresser")
OTHER_PAIR = ("table", "desk")


def pair_errors(cm: list[list[int]], classes: list[str], a: str, b: str) -> tuple[int, int]:
    i, j = classes.index(a), classes.index(b)
    # rows are true classes, columns predicted (train.py's layout)
    return cm[i][j], cm[j][i]


def load_runs(root: Path) -> dict[tuple[str, int], dict]:
    runs = {}
    for d in sorted(root.iterdir()):
        m = RUN_NAME.match(d.name)
        if not m or not (d / "pointnet.json").exists():
            continue
        r = json.loads((d / "pointnet.json").read_text())
        scale, seed = m.group(1), int(m.group(2))
        # the folder name is only a label; the json records what actually ran, so a misfiled run fails here, not in the report
        if r["config"].get("scale") != scale or r["config"]["seed"] != seed:
            sys.exit(f"{d.name}: json says scale={r['config'].get('scale')}, seed={r['config']['seed']}")
        if "val_confusion_matrix" not in r:
            sys.exit(f"{d.name}: no val_confusion_matrix (trained with an older train.py?)")
        runs[scale, seed] = r
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/hw3"))
    # the rule was agreed for seeds 0-3; runs/hw3 now also holds the follow-up (4-19), which must never enter the verdict
    # or overwrite its record, so the seeds are fixed here rather than taken from whatever folders exist
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--out", type=Path, default=Path("results/hw3_summary.json"))
    # off by default, so test numbers can't be seen before the val decision is made and written down
    parser.add_argument("--show-test", action="store_true")
    args = parser.parse_args()

    runs = {k: v for k, v in load_runs(args.root).items() if k[1] in args.seeds}
    # a seed counts only with all three conditions: the rule compares conditions within a seed
    seeds = sorted({s for _, s in runs if all((c, s) in runs for c in CONDITIONS)})
    if not seeds:
        sys.exit(f"no seed under {args.root} has all three conditions yet")
    classes = runs[CONDITIONS[0], seeds[0]]["classes"]

    rows = {}
    print(f"val ({PAIR[0]} <-> {PAIR[1]} errors; the rule is judged on these)")
    print(f"{'seed':>4s}  {'condition':9s} {'ns->dr':>6s} {'dr->ns':>6s} {'pair':>5s} {'other':>6s}  {'val acc':>7s}  {'best/ran':>8s}")
    for s in seeds:
        for c in CONDITIONS:
            r = runs[c, s]
            vcm = r["val_confusion_matrix"]
            ab, ba = pair_errors(vcm, classes, *PAIR)
            # every val error outside the two target cells: the exact complement of the pair count, so each error is counted once
            # (a nightstand called a chair counts here; a table called a dresser counts here; only ns<->dr is excluded)
            other = sum(sum(row) for row in vcm) - sum(vcm[i][i] for i in range(len(vcm))) - ab - ba
            rows[c, s] = {"val_pair_errors": ab + ba, "val_ns_to_dr": ab, "val_dr_to_ns": ba, "val_other_errors": other,
                          "val_accuracy": r["val"]["accuracy"], "best_epoch": r["config"]["best_epoch"],
                          "epochs_ran": len(r["history"])}
            row = rows[c, s]
            print(f"{s:4d}  {c:9s} {ab:6d} {ba:6d} {ab + ba:5d} {other:6d}  {row['val_accuracy']:7.4f}  "
                  f"{row['best_epoch']:>3d}/{row['epochs_ran']:<4d}")

    # the rule (decisions doc, agreed before running): real beats shuffled and none on pair errors in every seed; ties lose
    # real vs shuffled first: shuffled has the same extra input and the same perturbation, so it isolates the information
    beats = {other: [rows["real", s]["val_pair_errors"] < rows[other, s]["val_pair_errors"] for s in seeds]
             for other in ("shuffled", "none")}
    # guardrail (revised before any run, Dec 13): real must not add more non-target errors than none's own seed-to-seed range
    # non-target, not overall accuracy: fixing pair errors raises overall accuracy and could hide harm to other classes
    # mean of real minus mean of none equals the mean of the paired per-seed differences, so this uses the pairing
    none_other = [rows["none", s]["val_other_errors"] for s in seeds]
    real_other = [rows["real", s]["val_other_errors"] for s in seeds]
    spread = max(none_other) - min(none_other)
    other_increase = statistics.mean(real_other) - statistics.mean(none_other)
    pair_ok = all(beats["shuffled"]) and all(beats["none"])
    non_target_ok = other_increase <= spread
    print()
    print(f"real < shuffled on pair errors: {sum(beats['shuffled'])} of {len(seeds)} seeds")
    print(f"real < none     on pair errors: {sum(beats['none'])} of {len(seeds)} seeds")
    print(f"mean non-target val errors: none {statistics.mean(none_other):.2f}, real {statistics.mean(real_other):.2f} "
          f"(change {other_increase:+.2f}; none's range {spread})")
    criteria = f"pair criterion {'met' if pair_ok else 'not met'}; non-target criterion {'met' if non_target_ok else 'not met'}"
    # the rule was agreed for exactly 4 seeds; a partial batch gets no verdict-looking line, so it can't be quoted as one
    if len(seeds) != 4:
        print(f"RULE: NOT EVALUATED ({len(seeds)} of 4 seeds complete; so far: {criteria})")
    else:
        print(f"RULE: {'MET' if pair_ok and non_target_ok else 'NOT MET'}  ({criteria})")

    summary = {"seeds": seeds, "rule": {"evaluated": len(seeds) == 4, "pair_criterion": pair_ok, "non_target_criterion": non_target_ok,
                                        "real_beats_shuffled": beats["shuffled"], "real_beats_none": beats["none"],
                                        "mean_non_target_increase": other_increase, "none_non_target_range": spread},
               "runs": {f"{c}-s{s}": rows[c, s] for c, s in rows}}

    if args.show_test:
        print(f"\ntest (after the val decision; {PAIR[0]} <-> {PAIR[1]} and {OTHER_PAIR[0]} <-> {OTHER_PAIR[1]} errors)")
        print(f"{'seed':>4s}  {'condition':9s} {'ns<->dr':>7s} {'tbl<->dsk':>9s}  {'test acc':>8s}")
        for s in seeds:
            for c in CONDITIONS:
                r = runs[c, s]
                p = sum(pair_errors(r["confusion_matrix"], classes, *PAIR))
                q = sum(pair_errors(r["confusion_matrix"], classes, *OTHER_PAIR))
                rows[c, s] |= {"test_pair_errors": p, "test_table_desk_errors": q, "test_accuracy": r["test"]["accuracy"]}
                print(f"{s:4d}  {c:9s} {p:7d} {q:9d}  {r['test']['accuracy']:8.4f}")
        for c in CONDITIONS:
            print(f"mean {c:9s} test pair {statistics.mean(rows[c, s]['test_pair_errors'] for s in seeds):5.2f}"
                  f"  table/desk {statistics.mean(rows[c, s]['test_table_desk_errors'] for s in seeds):5.2f}"
                  f"  acc {statistics.mean(rows[c, s]['test_accuracy'] for s in seeds):.4f}")
        summary["runs"] = {f"{c}-s{s}": rows[c, s] for c, s in rows}

    # written every time, so the report's numbers come from a file rather than a copied terminal; test appears only with the flag
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()