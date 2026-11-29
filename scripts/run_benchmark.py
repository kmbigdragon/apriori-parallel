#!/usr/bin/env python3
"""Run the Apriori binary over datasets x algorithms x thread counts and save a CSV.

    python scripts/run_benchmark.py                          # default experiment
    python scripts/run_benchmark.py --quick                  # small smoke test (~1 min)
    python scripts/run_benchmark.py -d chess:0.6 accidents:0.5 -a seq cd -t 1 2 4 8 -r 5

Each row of the CSV is one run. Repetitions are interleaved (all configurations once,
then all again, ...) so that slow drifts such as CPU heating spread over every
configuration instead of penalising whichever ran last. Plot with plot_results.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = "apriori.exe" if os.name == "nt" else "apriori"

# dataset:min_support pairs; the sequential run of each takes a few seconds.
DEFAULT_DATASETS = ["chess:0.6", "mushroom:0.1", "accidents:0.5", "T40I10D100K:0.01", "kosarak:0.002"]
QUICK_DATASETS = ["chess:0.7", "T10I4D100K:0.001"]

FIELDS = [
    "dataset", "min_support", "algorithm", "threads", "schedule", "repeat",
    "time_total", "time_preprocess", "time_gen", "time_count", "time_load",
    "transactions", "frequent_itemsets", "max_k", "cpu", "logical_cpus",
]


def default_threads() -> list[int]:
    n = os.cpu_count() or 1
    counts, t = [], 1
    while t < n:
        counts.append(t)
        t *= 2
    return counts + [n]


def run_once(exe: Path, dataset: Path, support: str, algo: str, threads: int,
             schedule: str | None, timeout: float) -> dict:
    cmd = [str(exe), "-i", str(dataset), "-s", support, "-a", algo, "-t", str(threads), "--json"]
    if schedule:
        cmd += ["--schedule", schedule]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
    return json.loads(out.stdout)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-d", "--datasets", nargs="+", metavar="NAME:SUPPORT",
                   help="datasets in data/raw with their relative min support")
    p.add_argument("-a", "--algos", nargs="+", default=["seq", "cd", "dd", "atomic"])
    p.add_argument("-t", "--threads", nargs="+", type=int, default=default_threads())
    p.add_argument("-r", "--repeat", type=int, default=3)
    p.add_argument("--schedule", help="passed to --schedule (default: the program's default)")
    p.add_argument("--bin", type=Path, default=ROOT / "build" / "bin" / EXE)
    p.add_argument("-o", "--out", type=Path,
                   help="CSV file (default: results/bench_<date>_<time>.csv)")
    p.add_argument("--timeout", type=float, default=600, help="seconds allowed per run")
    p.add_argument("--quick", action="store_true", help="tiny experiment to check the pipeline")
    args = p.parse_args()

    if not args.bin.exists():
        p.error(f"{args.bin} not found; build first: cmake --build build")
    datasets = args.datasets or (QUICK_DATASETS if args.quick else DEFAULT_DATASETS)
    if args.quick:
        args.repeat = 1
    out = args.out or ROOT / "results" / f"bench_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    configs = []
    for spec in datasets:
        name, _, support = spec.partition(":")
        path = ROOT / "data" / "raw" / f"{name}.dat"
        if not support:
            p.error(f"'{spec}': expected NAME:SUPPORT, e.g. chess:0.6")
        if not path.exists():
            p.error(f"{path} not found; run scripts/download_datasets.py {name}")
        for algo in args.algos:
            for t in ([1] if algo == "seq" else args.threads):
                configs.append((name, path, support, algo, t))

    total = len(configs) * args.repeat
    print(f"{total} runs -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    machine = {"cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count()}
    frequent: dict[tuple[str, str], int] = {}
    started = time.time()

    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        done = 0
        for rep in range(1, args.repeat + 1):
            for name, path, support, algo, t in configs:
                done += 1
                r = run_once(args.bin, path, support, algo, t, args.schedule, args.timeout)
                levels = r["levels"]
                row = {
                    "dataset": name, "min_support": support, "algorithm": algo, "threads": t,
                    "schedule": r["schedule"], "repeat": rep,
                    "time_total": r["time_total"], "time_preprocess": r["time_preprocess"],
                    "time_gen": sum(l["time_gen"] for l in levels),
                    "time_count": sum(l["time_count"] for l in levels),
                    "time_load": r["time_load"], "transactions": r["transactions"],
                    "frequent_itemsets": r["frequent_itemsets"], "max_k": levels[-1]["k"],
                    **machine,
                }
                writer.writerow(row)
                f.flush()
                # Every algorithm must find the same itemsets.
                key = (name, support)
                if frequent.setdefault(key, r["frequent_itemsets"]) != r["frequent_itemsets"]:
                    print(f"  WARNING: {name} {support} {algo} t={t} found {r['frequent_itemsets']} "
                          f"itemsets, earlier runs found {frequent[key]}", file=sys.stderr)
                print(f"  [{done:4d}/{total}] rep {rep} {name:12s} s={support:7s} {algo:6s} "
                      f"t={t:<3d} {r['time_total']:8.3f} s", flush=True)

    print(f"Done in {time.time() - started:.0f} s. Plot with: "
          f"python scripts/plot_results.py {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
