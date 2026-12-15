"""Run hw3's experiment: PointNet with scale none / real / shuffled, paired by seed, each run in runs/hw3/<scale>-s<seed>/."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

# seed-major order: each seed's three conditions run back to back, so an interrupted batch leaves complete pairs behind
CONDITIONS = ("none", "real", "shuffled")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--root", type=Path, default=Path("runs/hw3"))
    args = parser.parse_args()
    # train.py's --points-dir and --meta defaults are relative to the working directory: from anywhere else every run
    # would fail inside its own log, one at a time, so check once here and say what to do
    if not Path("data/meta.json").exists():
        sys.exit("run this from the repo root (data/meta.json not found here)")

    total = len(args.seeds) * len(CONDITIONS)
    done = 0
    for seed in args.seeds:
        for scale in CONDITIONS:
            done += 1
            out = args.root / f"{scale}-s{seed}"
            # rerunning resumes: a finished run (its results file exists) is never retrained or overwritten
            if (out / "pointnet.json").exists():
                print(f"[{done}/{total}] {out.name}: done already, skipping")
                continue
            # a folder without results is an interrupted run; reusing it would mix two runs' progress, so stop and say so
            if out.exists():
                sys.exit(f"{out} exists but has no pointnet.json (an interrupted run?); delete that folder and rerun")
            out.mkdir(parents=True)
            # every other setting is train.py's default, i.e. the level-1 config; each run's json records the values used
            cmd = [sys.executable, "training/train.py", "--model", "pointnet", "--scale", scale,
                   "--seed", str(seed), "--out-dir", str(out)]
            print(f"[{done}/{total}] {out.name}: {' '.join(cmd[1:])}", flush=True)
            start = time.perf_counter()
            # the run's own output goes to a log beside its results, so this terminal shows one line per run
            with (out / "log.txt").open("w") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            # stop at the first failure: later runs would only repeat it, and a gap in the pairs is easier to see this way
            if result.returncode != 0:
                sys.exit(f"{out.name} failed (exit {result.returncode}); see {out / 'log.txt'}")
            print(f"    finished in {time.perf_counter() - start:.0f} s", flush=True)
    print(f"all {total} runs present under {args.root}; next: uv run python training/hw3_summary.py")


if __name__ == "__main__":
    main()