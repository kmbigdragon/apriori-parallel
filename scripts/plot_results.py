#!/usr/bin/env python3
"""Turn benchmark CSV files into figures for the report and a summary table.

    python scripts/plot_results.py results/bench_20261122_101500.csv
    python scripts/plot_results.py results/*.csv --out documents/report/figures

Writes:
    <out>/speedup.pdf      speedup T_seq / T_p against the number of threads
    <out>/efficiency.pdf   speedup / p
    <csv>_summary.csv      median times, speedup and efficiency per configuration

Times are the median over repetitions; the baseline is the median of `seq`.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FormatStrFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Fixed colour per algorithm (never per rank), validated for colour-vision deficiency.
# Marker shapes are a second channel so print in grey still works.
STYLE = {
    "cd":     {"color": "#2a78d6", "marker": "o", "label": "CD (Count Distribution)"},
    "dd":     {"color": "#eb6834", "marker": "s", "label": "DD (Data Distribution)"},
    "atomic": {"color": "#1baf7a", "marker": "^", "label": "Atomic (shared counters)"},
}
SHORT = {"cd": "CD", "dd": "DD", "atomic": "Atomic"}
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "pdf.fonttype": 42,  # embed TrueType so the PDF text stays selectable
})


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "min_support", "algorithm", "threads"]
    med = (df.groupby(keys, as_index=False)
             .agg(time_total=("time_total", "median"), time_gen=("time_gen", "median"),
                  time_count=("time_count", "median"), runs=("time_total", "size"),
                  frequent_itemsets=("frequent_itemsets", "first")))
    base = med[med.algorithm == "seq"].set_index(["dataset", "min_support"]).time_total
    if base.empty:
        sys.exit("no 'seq' runs in the CSV: the speedup baseline is missing")
    med["t_seq"] = [base.get((d, s), float("nan")) for d, s in zip(med.dataset, med.min_support)]
    med["speedup"] = med.t_seq / med.time_total
    med["efficiency"] = med.speedup / med.threads
    return med


def place_labels(ax, ends, min_gap):
    """Direct labels at the right end of each line, nudged apart vertically."""
    ends = sorted(ends, key=lambda e: e[1])
    ys = []
    for _, y, _ in ends:
        ys.append(max(y, ys[-1] + min_gap) if ys else y)
    for (x, _, text), y in zip(ends, ys):
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", color=INK_2, fontsize=8)


def plot_metric(med: pd.DataFrame, metric: str, ylabel: str, path: Path) -> None:
    par = med[med.algorithm != "seq"]
    groups = list(par.groupby(["dataset", "min_support"], sort=False))
    if not groups:
        sys.exit("no parallel runs to plot")
    ncols = min(3, len(groups))
    nrows = (len(groups) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols + 0.6, 2.3 * nrows + 0.6),
                             squeeze=False)
    threads = sorted(par.threads.unique())

    for ax, ((dataset, support), g) in zip(axes.flat, groups):
        top = g[metric].max()
        # Reference: ideal linear speedup, or efficiency 1.
        if metric == "speedup":
            ymax = max(2.0, top * 1.25)
            ax.plot(threads, threads, ls=(0, (4, 3)), lw=1, color=MUTED, zorder=1)
            xl = min(threads[-1], ymax) * 0.92  # label the ideal line just before it leaves the plot
            ax.annotate("lý tưởng", (xl, xl), xytext=(-3, 3), textcoords="offset points",
                        ha="right", va="bottom", color=MUTED, fontsize=7.5)
        else:
            ax.axhline(1.0, ls=(0, (4, 3)), lw=1, color=MUTED, zorder=1)
            ymax = max(1.1, top * 1.1)
        ends = []
        for algo in [a for a in STYLE if a in set(g.algorithm)]:
            s = g[g.algorithm == algo].sort_values("threads")
            st = STYLE[algo]
            ax.plot(s.threads, s[metric], color=st["color"], marker=st["marker"], lw=1.6,
                    ms=5.5, mec="white", mew=1, zorder=3, clip_on=False)
            ends.append((s.threads.iloc[-1], s[metric].iloc[-1], SHORT[algo]))
        place_labels(ax, ends, min_gap=ymax * 0.07)

        # Linear x keeps the ideal speedup a straight line.
        ax.set_xticks(threads, [str(t) for t in threads])
        ax.set_xlim(0, threads[-1] * 1.22)  # room for the direct labels
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g" if metric == "speedup" else "%.1f"))
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{dataset}  (minsup = {support})", loc="left")
        ax.set_xlabel("Số luồng")
        ax.set_ylabel(ylabel)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)

    handles = [plt.Line2D([], [], color=STYLE[a]["color"], marker=STYLE[a]["marker"], lw=1.6,
                          ms=5.5, mec="white", label=STYLE[a]["label"])
               for a in STYLE if a in set(par.algorithm)]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               labelcolor=INK_2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+", type=Path, help="CSV files written by run_benchmark.py")
    p.add_argument("--out", type=Path, default=ROOT / "documents" / "report" / "figures",
                   help="directory for the figures")
    p.add_argument("--format", default="pdf", help="pdf (for LaTeX) or png")
    args = p.parse_args()

    df = pd.concat([pd.read_csv(f, dtype={"min_support": str}) for f in args.csv], ignore_index=True)
    med = summarise(df)

    summary = args.csv[0].with_name(args.csv[0].stem + "_summary.csv")
    med.to_csv(summary, index=False, float_format="%.4f")
    print(f"  wrote {summary}")

    args.out.mkdir(parents=True, exist_ok=True)
    plot_metric(med, "speedup", "Tăng tốc (speedup)", args.out / f"speedup.{args.format}")
    plot_metric(med, "efficiency", "Hiệu suất (efficiency)", args.out / f"efficiency.{args.format}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
