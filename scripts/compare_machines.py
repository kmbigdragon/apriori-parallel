#!/usr/bin/env python3
"""Compare benchmark results from several machines and print summary tables.

    python scripts/compare_machines.py \
        M1=results/bench_35runs.csv \
        M2=results/bench_20261130_015810.csv \
        M3=results/bench_x35.csv \
        "M4=results/all_3-45_run/consummer/run_*/*.csv"

Each argument is LABEL=PATH. PATH may be a glob (quote it so the shell leaves it alone);
files ending in _summary.csv are skipped. Several files under one label are pooled.

Writes results/machines_summary.csv (one row per machine x configuration: median time,
IQR, CV, speedup and efficiency against the median of seq) and prints the tables used in
results/summary_4_machines.md as Markdown.

The number of physical cores is not in the CSV. It defaults to logical_cpus / 2 (2-way
SMT, true for every machine measured so far); override with --physical M1=2 M2=8 ...
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ["chess", "mushroom", "accidents", "T40I10D100K", "kosarak"]
ALGOS = ["cd", "dd", "atomic"]


def geomean(x: pd.Series) -> float:
    return float(np.exp(np.log(x).mean()))


def table(df: pd.DataFrame, digits: int = 2) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def load(specs: list[str]) -> pd.DataFrame:
    frames = []
    for spec in specs:
        label, sep, pattern = spec.partition("=")
        if not sep:
            sys.exit(f"'{spec}': expected LABEL=PATH")
        files = sorted(f for f in glob.glob(pattern) if not f.endswith("_summary.csv"))
        if not files:
            sys.exit(f"{label}: no file matches {pattern}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df["machine"] = label
        frames.append(df)
        print(f"{label}: {len(files)} file(s), {len(df)} runs", file=sys.stderr)
    return pd.concat(frames, ignore_index=True)


def physical_cores(df: pd.DataFrame, overrides: list[str]) -> tuple[dict, dict]:
    """(physical, logical) cores per machine; physical = logical / 2 unless overridden."""
    logical = {m: int(n) for m, n in df.groupby("machine").logical_cpus.first().items()}
    phys = {m: max(1, n // 2) for m, n in logical.items()}
    for spec in overrides:
        label, _, n = spec.partition("=")
        phys[label] = int(n)
    return phys, logical


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["machine", "dataset", "algorithm", "threads"]
    g = df.groupby(keys).time_total
    s = g.agg(median="median", mean="mean", std="std", runs="size",
              q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75)).reset_index()
    t_seq = s[s.algorithm == "seq"].set_index(["machine", "dataset"])["median"]
    s["t_seq"] = [t_seq[(m, d)] for m, d in zip(s.machine, s.dataset)]
    s["speedup"] = s.t_seq / s["median"]
    s["efficiency"] = s.speedup / s.threads
    s["cv_pct"] = 100 * s["std"] / s["mean"]
    s["iqr_pct"] = 100 * (s.q3 - s.q1) / s["median"]
    return s


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", metavar="LABEL=PATH")
    p.add_argument("--physical", nargs="*", default=[], metavar="LABEL=N",
                   help="physical cores per machine (default: logical_cpus / 2)")
    p.add_argument("-o", "--out", type=Path, default=ROOT / "results" / "machines_summary.csv")
    args = p.parse_args()

    df = load(args.inputs)
    machines = list(dict.fromkeys(df.machine))
    datasets = [d for d in DATASETS if d in set(df.dataset)] + \
               sorted(set(df.dataset) - set(DATASETS))

    # Every configuration must find the same itemsets, on every machine.
    n_found = df.groupby("dataset").frequent_itemsets.nunique()
    if (n_found > 1).any():
        print(f"WARNING: itemset counts differ for {list(n_found[n_found > 1].index)}",
              file=sys.stderr)

    phys, logical = physical_cores(df, args.physical)

    s = summarise(df)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(args.out, index=False, float_format="%.6g")
    med = s.set_index(["machine", "dataset", "algorithm", "threads"])["median"]

    print("\n### Runs\n")
    info = pd.DataFrame({
        m: {"logical CPUs": int(logical[m]), "physical (assumed)": phys[m],
            "threads tested": " ".join(map(str, sorted(df[df.machine == m].threads.unique()))),
            "runs per config": int(s[s.machine == m].runs.min()),
            "total runs": int((df.machine == m).sum())}
        for m in machines}).T
    info.index.name = "machine"
    print(table(info))

    print("\n### Median T_seq (s)\n")
    t = s[s.algorithm == "seq"].pivot(index="dataset", columns="machine", values="median")
    t = t.loc[datasets, machines]
    fastest = t.min(axis=1)
    t.loc["geomean vs fastest"] = [geomean(t[m].loc[datasets] / fastest) for m in machines]
    print(table(t, 3))

    print("\n### CD speedup S = T_seq / T_p at physical cores and at all logical CPUs\n")
    rows = {}
    for d in datasets:
        r = {}
        for m in machines:
            P, L = phys[m], int(logical[m])
            sp, sl = med[(m, d, "seq", 1)] / med[(m, d, "cd", P)], med[(m, d, "seq", 1)] / med[(m, d, "cd", L)]
            r[f"{m} p={P}"] = sp
            r[f"{m} p={L}"] = sl
        rows[d] = r
    cd = pd.DataFrame(rows).T
    cd.index.name = "dataset"
    cd.loc["geomean"] = cd.apply(geomean)
    print(table(cd))

    print("\n### Geomean speedup over datasets, per strategy and thread count\n")
    gm = (s[s.algorithm != "seq"].groupby(["machine", "algorithm", "threads"]).speedup
          .apply(geomean).unstack("threads"))
    gm = gm.reindex([(m, a) for m in machines for a in ALGOS])
    gm.index = [f"{m} {a}" for m, a in gm.index]
    gm.index.name = "machine / strategy"
    gm.columns = [f"p={c}" for c in gm.columns]
    print(table(gm.map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")))

    print("\n### Best configuration per machine and dataset\n")
    par = s[s.algorithm != "seq"]
    best = par.loc[par.groupby(["machine", "dataset"])["median"].idxmin()]
    cells = {m: {d: "" for d in datasets} for m in machines}
    for _, r in best.iterrows():
        cells[r.machine][r.dataset] = (f"{r.algorithm} p={r.threads}: {r['median']:.3f} s, "
                                       f"S={r.speedup:.2f}, E={r.efficiency:.2f}")
    b = pd.DataFrame(cells).loc[datasets, machines]
    b.index.name = "dataset"
    print(table(b))

    print("\n### Scaling summary (CD, geomean over datasets)\n")
    rows = {}
    for m in machines:
        P, L = phys[m], int(logical[m])

        def kf(speedup: float, p: int) -> float:  # Karp-Flatt experimentally determined serial fraction
            return (1 / speedup - 1 / p) / (1 - 1 / p)

        vals = {k: [] for k in ["S(P)", "E(P)", "S(L)", "E(L)", "SMT gain S(L)/S(P)",
                                "T_seq / T_cd(1)", "relative S(L) vs cd p=1", "Karp-Flatt e at L",
                                "atomic / cd time at L", "dd / cd time at L"]}
        for d in datasets:
            seq, c1, cP, cL = (med[(m, d, "seq", 1)], med[(m, d, "cd", 1)],
                               med[(m, d, "cd", P)], med[(m, d, "cd", L)])
            vals["S(P)"].append(seq / cP)
            vals["E(P)"].append(seq / cP / P)
            vals["S(L)"].append(seq / cL)
            vals["E(L)"].append(seq / cL / L)
            vals["SMT gain S(L)/S(P)"].append(cP / cL)
            vals["T_seq / T_cd(1)"].append(seq / c1)
            vals["relative S(L) vs cd p=1"].append(c1 / cL)
            vals["Karp-Flatt e at L"].append(kf(c1 / cL, L))
            vals["atomic / cd time at L"].append(med[(m, d, "atomic", L)] / cL)
            vals["dd / cd time at L"].append(med[(m, d, "dd", L)] / cL)
        rows[f"{m} (P={P}, L={L})"] = {k: geomean(pd.Series(v)) for k, v in vals.items()}
    sc = pd.DataFrame(rows).T
    sc.index.name = "machine"
    print(table(sc))

    print("\n### Run-to-run variability of time_total (% over all configurations)\n")
    v = s.groupby("machine")[["cv_pct", "iqr_pct"]].agg(["median", "max"]).loc[machines]
    v.columns = ["CV median", "CV max", "IQR/median median", "IQR/median max"]
    v.index.name = "machine"
    print(table(v, 1))

    print(f"\n<!-- per-configuration summary -> {args.out} -->")
    return 0


if __name__ == "__main__":
    sys.exit(main())
