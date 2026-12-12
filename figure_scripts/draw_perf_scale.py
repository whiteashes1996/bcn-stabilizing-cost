"""Draw Fig. 5 (perf_scale.pdf) from results/exp17_curve_a.csv.

Combined single-panel log-log plot of median t_total (solid, circles, min--max
band) and t_core (dashed, triangles) for |S| in {12, 16, 20}, alongside VI
(tol 1e-6, dash-dot squares) and a slope-1 reference line.
"""
from __future__ import annotations

import csv
import os
import sys
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CSV_PATH = os.path.join(REPO, "results", "exp17_curve_a.csv")
DEFAULT_OUT = os.path.join(REPO, "results", "exp17_perf_scale.pdf")


def main(out_path: str = DEFAULT_OUT) -> None:
    ga: dict[tuple[int, int], list[dict]] = {}
    with open(CSV_PATH, encoding="utf-8") as fh:
        _hdr = fh.readline()
        for r in csv.DictReader(fh):
            key = (int(r["core_size"]), int(r["N"]))
            ga.setdefault(key, []).append(r)

    cores = sorted({k[0] for k in ga})
    ns = sorted({k[1] for k in ga})
    colors = {12: "#1a7f37", 16: "#1f6feb", 20: "#d1495b"}

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    })
    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    for core in cores:
        c = colors[core]
        md_tot = [median([float(r["t_master"]) for r in ga[(core, N)]]) for N in ns]
        lo_tot = [min(float(r["t_master"]) for r in ga[(core, N)]) for N in ns]
        hi_tot = [max(float(r["t_master"]) for r in ga[(core, N)]) for N in ns]
        md_core = [median([float(r["t_core"]) for r in ga[(core, N)]]) for N in ns]
        ax.plot(ns, md_tot, "o-", color=c, lw=1.7, ms=4.5, zorder=4)
        ax.fill_between(ns, lo_tot, hi_tot, color=c, alpha=0.16, lw=0, zorder=2)
        ax.plot(ns, md_core, "^--", color=c, lw=1.4, ms=4.5, zorder=3)

    vi_md = [median([float(r["t_vi"]) for r in ga[(16, N)]]) for N in ns]
    ax.plot(ns, vi_md, "s-.", color="#555555", lw=1.4, ms=4.0, zorder=3)

    top_tot = median([float(r["t_master"]) for r in ga[(max(cores), ns[-1])]])
    ref = [top_tot * N / ns[-1] for N in ns]
    ax.plot(ns, ref, ":", color="#888888", lw=1.1, zorder=1)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xlabel("N")
    ax.set_ylabel("time [s]")

    handles = [
        Line2D([0], [0], color=colors[12], lw=2.0, label=r"$|S|=12$"),
        Line2D([0], [0], color=colors[16], lw=2.0, label=r"$|S|=16$"),
        Line2D([0], [0], color=colors[20], lw=2.0, label=r"$|S|=20$"),
        Line2D([0], [0], color="#333333", lw=1.6, marker="o", ms=4.5, label=r"$t_{\mathrm{total}}$"),
        Line2D([0], [0], color="#333333", lw=1.4, ls="--", marker="^", ms=4.5, label=r"$t_{\mathrm{core}}$"),
        Line2D([0], [0], color="#555555", lw=1.4, ls="-.", marker="s", ms=4.0, label=r"VI (tol $10^{-6}$)"),
        Line2D([0], [0], color="#888888", lw=1.1, ls=":", label="slope 1"),
    ]
    ax.legend(handles=handles, ncol=2, loc="upper left", frameon=True, framealpha=0.92, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Wrote {out_path}")
    for core in cores:
        med20 = median([float(r["t_master"]) for r in ga[(core, ns[-1])]])
        print(f"  N={ns[-1]} |S|={core}: median t_master={med20:.4f}s")
    print(f"  N={ns[-1]} VI(|S|=16): median t_vi={vi_md[-1]:.4f}s")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    main(out)
