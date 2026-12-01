#!/usr/bin/env python3
"""Figures comparing several machines, for the experiments chapter of the report.

    python scripts/plot_machines.py \
        M1=results/bench_35runs.csv \
        M2=results/bench_20261130_015810.csv \
        M3=results/bench_x35.csv \
        "M4=results/all_3-45_run/consummer/run_*/*.csv" \
        --physical M1=2 M2=8 M3=8 M4=4 \
        --names M1=i5-6300U "M2=Ryzen 7 8840HS" M3=i7-11800H "M4=Ryzen 5 7235HS"

Inputs are the same as compare_machines.py. Writes to documents/report/figures/
(--out to change it, --format png for previews):

    machines_speedup.pdf     CD speedup and efficiency against threads, one line per machine
    machines_strategies.pdf  speedup of cd / dd / atomic, one panel per dataset x machine
    machines_times.pdf       sequential time and best parallel time, per dataset and machine
    machines_breakdown.pdf   share of the sequential time spent in each phase
    machines_noise.pdf       spread of repeated runs around the median of their configuration

Times are medians over repetitions; speedup is T_seq / T_p on the same machine.
A hollow marker means p > physical cores, i.e. two hardware threads share a core (SMT).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from compare_machines import ALGOS, DATASETS, geomean, load, physical_cores, summarise
from plot_results import GRID, INK, INK_2, MUTED, SHORT, STYLE  # also sets the shared rcParams

import matplotlib.pyplot as plt  # noqa: E402  (backend chosen by plot_results)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# One colour per machine, in the order the machines are given (never by rank). These four
# slots pass every check of the dataviz palette validator on a white surface, for all pairs
# (worst CVD dE 8.3), and avoid the blue/orange/aqua already used for the strategies.
# Yellow is below 3:1 contrast, so every series also has its own marker and a direct label.
MACHINE_COLORS = ["#6a4ce2", "#ec4647", "#008a17", "#f2a600"]
MACHINE_MARKERS = ["o", "s", "D", "^"]
ACCENT, GRAY_1, GRAY_2 = "#257de0", "#9c9c9c", "#d4d4d4"
IDEAL = dict(ls=(0, (4, 3)), lw=1, color=MUTED, zorder=1)


def style_axes(ax, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def draw_series(ax, x, y, color, marker, smt_from: int, lw=1.6, ms=5.0) -> None:
    """Line with markers: filled up to the physical core count, hollow beyond it (SMT)."""
    x, y = np.asarray(x), np.asarray(y)
    ax.plot(x, y, color=color, lw=lw, zorder=3, solid_capstyle="round")
    core = x <= smt_from
    ax.plot(x[core], y[core], ls="none", marker=marker, ms=ms, color=color,
            mec="white", mew=1, zorder=4, clip_on=False)
    ax.plot(x[~core], y[~core], ls="none", marker=marker, ms=ms, mfc="white",
            mec=color, mew=1.3, zorder=4, clip_on=False)


def thread_ticks(ax, threads) -> None:
    ax.set_xticks(threads, [str(t) for t in threads])


def fig_scaling(s, machines, style, phys, path) -> None:
    cd = s[s.algorithm == "cd"]
    agg = (cd.groupby(["machine", "threads"]).speedup
             .agg(gm=geomean, lo="min", hi="max").reset_index())
    pmax = int(agg.threads.max())
    threads = sorted(agg.threads.unique())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.2))

    ymax = agg.hi.max() * 1.08
    a1.plot([1, pmax], [1, pmax], **IDEAL)
    a1.annotate("lý tưởng", (ymax * 0.93, ymax * 0.93), xytext=(-3, 2), textcoords="offset points",
                ha="right", va="bottom", color=MUTED, fontsize=7.5)
    a2.axhline(1.0, **IDEAL)
    eff_max = 0.0
    for m in machines:
        g = agg[agg.machine == m].sort_values("threads")
        col, mk = style[m][:2]
        a1.fill_between(g.threads, g.lo, g.hi, color=col, alpha=0.10, lw=0, zorder=2)
        draw_series(a1, g.threads, g.gm, col, mk, phys[m])
        eff = g.gm / g.threads
        eff_max = max(eff_max, (g.hi / g.threads).max())
        a2.fill_between(g.threads, g.lo / g.threads, g.hi / g.threads, color=col, alpha=0.10,
                        lw=0, zorder=2)
        draw_series(a2, g.threads, eff, col, mk, phys[m])
    # Direct label at the end of each line: to the right, or above the end point when
    # another machine's line passes just to its right.
    for m in machines:
        g = agg[agg.machine == m].sort_values("threads")
        x, y = g.threads.iloc[-1], g.gm.iloc[-1]
        crowded = any(abs(np.interp(x * 1.08, o.threads, o.gm) - y) < 0.06 * ymax
                      for o in (agg[agg.machine == n].sort_values("threads")
                                for n in machines if n != m) if o.threads.max() > x)
        if crowded:
            a1.annotate(m, (x, y), xytext=(0, 7), textcoords="offset points", ha="center",
                        va="bottom", color=INK_2, fontsize=8)
        else:
            a1.annotate(m, (x, y), xytext=(7, 0), textcoords="offset points", va="center",
                        color=INK_2, fontsize=8)

    for ax in (a1, a2):
        thread_ticks(ax, threads)
        ax.set_xlim(0, pmax * 1.1)
        ax.set_xlabel("Số luồng p")
        style_axes(ax)
    a1.set_ylim(0, ymax)
    a1.set_ylabel("Tăng tốc  T_seq / T_p")
    a1.set_title("(a) Tăng tốc của CD", loc="left")
    a2.set_ylim(0, max(1.15, eff_max * 1.05))
    a2.set_ylabel("Hiệu suất  S_p / p")
    a2.set_title("(b) Hiệu suất của CD", loc="left")

    handles = [Line2D([], [], color=style[m][0], marker=style[m][1], lw=1.6, ms=5, mec="white",
                      label=style[m][2]) for m in machines]
    handles += [Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=INK_2,
                       label="điểm rỗng: p > số nhân vật lý (SMT)"),
                Patch(color=INK_2, alpha=0.15, lw=0, label="dải: min–max qua 5 bộ dữ liệu")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, labelcolor=INK_2,
               fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    save(fig, path)


def fig_strategies(s, machines, datasets, style, phys, path) -> None:
    fig, axes = plt.subplots(len(datasets), len(machines),
                             figsize=(7.4, 1.55 * len(datasets) + 0.7), sharey="col", squeeze=False)
    for c, m in enumerate(machines):
        sm = s[(s.machine == m) & (s.algorithm != "seq")]
        threads = sorted(sm.threads.unique())
        ymax = sm.speedup.max() * 1.12
        for r, d in enumerate(datasets):
            ax = axes[r, c]
            g = sm[sm.dataset == d]
            ax.plot([1, threads[-1]], [1, threads[-1]], **IDEAL)
            for algo in ALGOS:
                a = g[g.algorithm == algo].sort_values("threads")
                draw_series(ax, a.threads, a.speedup, STYLE[algo]["color"], STYLE[algo]["marker"],
                            phys[m], lw=1.3, ms=4.0)
            thread_ticks(ax, threads)
            ax.tick_params(labelsize=7)
            ax.set_xlim(0.5, threads[-1] * 1.06)
            ax.set_ylim(0, ymax)
            style_axes(ax)
            if r == 0:
                ax.set_title(style[m][3], loc="left", fontsize=8)
            if c == 0:
                ax.set_ylabel(d, fontsize=9, color=INK)
            if r == len(datasets) - 1:
                ax.set_xlabel("Số luồng p", fontsize=8)
    handles = [Line2D([], [], color=STYLE[a]["color"], marker=STYLE[a]["marker"], lw=1.4, ms=4.5,
                      mec="white", label=STYLE[a]["label"]) for a in ALGOS]
    handles.append(Line2D([], [], ls=IDEAL["ls"], lw=1, color=MUTED, label="lý tưởng (S = p)"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, labelcolor=INK_2,
               fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 1 - 0.3 / fig.get_figheight(),
             "Trục tung: tăng tốc T_seq / T_p, mỗi cột (máy) một thang đo.  "
             "Điểm rỗng: p > số nhân vật lý (SMT).",
             ha="center", va="top", color=MUTED, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()), h_pad=0.6, w_pad=0.4)
    save(fig, path)


def grouped_hbars(ax, values: pd.DataFrame, machines, style) -> list[float]:
    """values: index = dataset, columns = machine. Returns the y centre of each group."""
    n = len(machines)
    band, gap = 0.8, 0.7  # bar slot height, empty space between groups
    centres = []
    for i, d in enumerate(values.index):
        top = i * (n * band + gap)
        centres.append(top + (n - 1) * band / 2)
        for j, m in enumerate(machines):
            ax.barh(top + j * band, values.loc[d, m], height=band * 0.78,
                    color=style[m][0], zorder=3)
    ax.set_yticks(centres, list(values.index))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-band, len(values) * (n * band + gap) - gap)
    ax.invert_yaxis()
    style_axes(ax, "x")
    return centres


def fig_times(s, machines, datasets, style, path) -> None:
    t_seq = s[s.algorithm == "seq"].pivot(index="dataset", columns="machine", values="median")
    par = s[s.algorithm != "seq"]
    t_best = par.groupby(["dataset", "machine"])["median"].min().unstack()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    grouped_hbars(a1, t_seq.loc[datasets, machines], machines, style)
    grouped_hbars(a2, t_best.loc[datasets, machines], machines, style)
    a1.set_title("(a) Tuần tự (seq, 1 luồng)", loc="left")
    a2.set_title("(b) Cấu hình song song nhanh nhất", loc="left")
    for ax in (a1, a2):
        ax.set_xlabel("Thời gian khai phá (giây, trung vị)")
        ax.set_xlim(0, None)
    handles = [Patch(color=style[m][0], label=style[m][2]) for m in machines]
    fig.legend(handles=handles, loc="upper center", ncol=len(machines), frameon=False,
               labelcolor=INK_2, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    save(fig, path)


def fig_breakdown(df, machines, datasets, path) -> None:
    seq = df[df.algorithm == "seq"]
    med = seq.groupby(["dataset", "machine"])[["time_count", "time_gen", "time_preprocess"]].median()
    share = 100 * med.div(med.sum(axis=1), axis=0)  # per machine
    mid = share.groupby("dataset").median().loc[datasets]  # one bar per dataset
    lo = share.groupby("dataset").time_count.min()
    hi = share.groupby("dataset").time_count.max()
    parts = [("time_count", "Đếm support (gồm pass 1)", ACCENT),
             ("time_gen", "Sinh ứng viên + dựng trie", GRAY_1),
             ("time_preprocess", "Tiền xử lý (mã hoá lại)", GRAY_2)]
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(datasets) + 1.0))
    for i, d in enumerate(datasets):
        left = 0.0
        for col, _, color in parts:
            ax.barh(i, mid.loc[d, col], left=left, height=0.62, color=color, zorder=3)
            left += mid.loc[d, col]
        # The counting segment is always wide, so its label fits inside with room to spare.
        ax.text(1.5, i, f"{mid.loc[d, 'time_count']:.1f}%   ({len(machines)} máy: "
                        f"{lo[d]:.1f}–{hi[d]:.1f}%)",
                va="center", ha="left", color="white", fontsize=7.5, zorder=4)
    ax.set_yticks(range(len(datasets)), datasets)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Tỉ lệ trong thời gian chạy tuần tự (%, trung vị qua các máy)")
    style_axes(ax, "x")
    handles = [Patch(color=c, label=lab) for _, lab, c in parts]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, labelcolor=INK_2,
               fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    save(fig, path)


def fig_noise(df, s, machines, style, path) -> None:
    keys = ["machine", "dataset", "algorithm", "threads"]
    rel = df.time_total / df.groupby(keys).time_total.transform("median")
    data = [rel[df.machine == m].to_numpy() for m in machines]
    cv = s.groupby("machine").cv_pct.median()
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.axhline(1.0, color=MUTED, lw=0.8, zorder=1)
    bp = ax.boxplot(data, whis=(5, 95), showfliers=False, widths=0.45, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.2), zorder=3)
    for k, m in enumerate(machines):
        col = style[m][0]
        bp["boxes"][k].set(facecolor=col + "26", edgecolor=col, lw=1.3)  # ~15% wash
        for part in ("whiskers", "caps"):
            for line in bp[part][2 * k: 2 * k + 2]:
                line.set(color=col, lw=1.2)
        top = np.percentile(data[k], 95)
        ax.annotate(f"CV {cv[m]:.1f}%", (k + 1, top), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", color=INK_2, fontsize=7.5)
    ax.set_xticks(range(1, len(machines) + 1), [style[m][3] for m in machines], fontsize=7.5)
    ax.set_ylabel("Thời gian / trung vị của cấu hình")
    ax.set_title("Độ dao động giữa các lần lặp (hộp: 25–75%, râu: 5–95%)", loc="left", fontsize=9)
    ax.set_ylim(None, ax.get_ylim()[1] * 1.03)
    style_axes(ax)
    fig.tight_layout()
    save(fig, path)


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", metavar="LABEL=PATH")
    p.add_argument("--physical", nargs="*", default=[], metavar="LABEL=N",
                   help="physical cores per machine (default: logical_cpus / 2)")
    p.add_argument("--names", nargs="*", default=[], metavar="LABEL=NAME",
                   help="CPU name shown next to each label in the figures")
    p.add_argument("--out", type=Path, default=ROOT / "documents" / "report" / "figures")
    p.add_argument("--format", default="pdf", help="pdf (for LaTeX) or png")
    args = p.parse_args()

    df = load(args.inputs)
    machines = list(dict.fromkeys(df.machine))
    if len(machines) > len(MACHINE_COLORS):
        p.error(f"at most {len(MACHINE_COLORS)} machines per figure (validated palette)")
    datasets = [d for d in DATASETS if d in set(df.dataset)] + \
               sorted(set(df.dataset) - set(DATASETS))
    phys, logical = physical_cores(df, args.physical)
    names = dict(n.partition("=")[::2] for n in args.names)
    style = {}
    for i, m in enumerate(machines):
        head = f"{m} · {names[m]}" if m in names else m
        style[m] = (MACHINE_COLORS[i], MACHINE_MARKERS[i], f"{head} ({phys[m]}/{logical[m]})",
                    f"{head}\n{phys[m]} nhân / {logical[m]} luồng")

    s = summarise(df)
    out, ext = args.out, args.format
    out.mkdir(parents=True, exist_ok=True)
    fig_scaling(s, machines, style, phys, out / f"machines_speedup.{ext}")
    fig_strategies(s, machines, datasets, style, phys, out / f"machines_strategies.{ext}")
    fig_times(s, machines, datasets, style, out / f"machines_times.{ext}")
    fig_breakdown(df, machines, datasets, out / f"machines_breakdown.{ext}")
    fig_noise(df, s, machines, style, out / f"machines_noise.{ext}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
