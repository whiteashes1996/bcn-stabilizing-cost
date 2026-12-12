"""Draw Fig. 7 (figures/joint_G0.pdf) for Section 5.3.

Reads bcn-stabilizing-cost/results/exp23_mcc_G0_nodes.csv and
exp23_mcc_G0_arcs.csv and plots the 14-state folded mammalian cell-cycle kernel
plus absorbing sink omega at lambda = 1/2:
  - Solid dark arcs: local excess 0 (arcs of G_0(S), 12 arcs)
  - Red dashed arcs: negative local excess (2 arcs: 498->378, 378->316)
  - Light grey arcs: positive local excess (14 arcs)
  - Red-tinted filled nodes: 8 states that do NOT reach omega in G_0(S)
  - White nodes: 6 states that reach omega in G_0(S)
  - Absorbing sink omega at the far right.
"""
from __future__ import annotations

import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
NODES_CSV = os.path.join(REPO, "results", "exp23_mcc_G0_nodes.csv")
ARCS_CSV = os.path.join(REPO, "results", "exp23_mcc_G0_arcs.csv")
DEFAULT_OUT = os.path.join(
    os.path.dirname(REPO), "stab-min-cost", "figures", "joint_G0.pdf"
)


def load_graph():
    nodes = {}
    with open(NODES_CSV, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            nodes[r["x"]] = int(r["reachable_in_G0"])

    arcs = []
    with open(ARCS_CSV, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            arcs.append((
                r["x"],
                r["y"],
                r["u"],
                float(r["eps"]),
                int(r["in_G0"]),
                int(r["sign"]),
            ))
    return nodes, arcs


def draw_arc(ax, p1, p2, rad, color, lw, ls, zorder, r_src=0.33, r_dst=0.33):
    patch = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color,
        linewidth=lw,
        linestyle=ls,
        shrinkA=r_src * 36.0,
        shrinkB=r_dst * 36.0,
        zorder=zorder,
    )
    ax.add_patch(patch)


def main(out_path: str = DEFAULT_OUT):
    nodes, arcs = load_graph()

    # Hand-crafted clean planar-like layout:
    # Left: 7-cycle (378->316->284->416->477->469->498->378) + feeder 380
    # Middle: reachable states (12, 508 -> 44, 106, 252, 108)
    # Right: absorbing sink omega
    cx, cy = 1.65, 2.35
    rx, ry = 1.45, 1.55
    # Place 498 (top-right) and 378 (mid-right) facing the reachable column,
    # and 284 (bottom-right) near 380.
    cycle_angles_deg = {
        "498": 38,
        "469": 92,
        "477": 144,
        "416": 196,
        "284": 248,
        "316": 300,
        "378": 350,
    }
    pos = {}
    for nid, deg in cycle_angles_deg.items():
        th = math.radians(deg)
        pos[nid] = (cx + rx * math.cos(th), cy + ry * math.sin(th))

    # Feeder node 380 sits below-right of 284, feeding 284 (G_0) and 12 (pos)
    pos["380"] = (3.40, 0.45)

    # Reachable column 1 (2-step to omega)
    pos["12"] = (4.85, 0.85)
    pos["508"] = (4.85, 3.65)

    # Reachable column 2 (1-step exits to omega)
    pos["106"] = (6.35, 4.15)
    pos["44"] = (6.35, 3.05)
    pos["108"] = (6.35, 1.95)
    pos["252"] = (6.35, 0.85)

    # Absorbing sink omega
    pos["omega"] = (8.15, 2.50)

    # Custom curvatures so parallel arcs and cross-column arcs never collide
    pair_count = {}
    for x, y, u, eps, in_g0, sign in arcs:
        pair_count[(x, y)] = pair_count.get((x, y), 0) + 1

    custom_rad = {
        ("498", "378", "1"): -0.18,
        ("378", "316", "1"): -0.18,
        ("316", "284", "1"): -0.10,
        ("316", "284", "2"): -0.34,
        ("284", "416", "1"): -0.10,
        ("284", "416", "2"): -0.34,
        ("416", "477", "1"): -0.10,
        ("416", "477", "2"): -0.34,
        ("477", "469", "1"): -0.10,
        ("477", "469", "2"): -0.34,
        ("469", "498", "1"): -0.10,
        ("469", "498", "2"): -0.34,
        ("498", "106", "2"): -0.14,
        ("378", "44", "2"): 0.08,
        ("380", "284", "1"): -0.12,
        ("380", "12", "2"): 0.06,
        ("508", "380", "1"): 0.22,
        ("12", "508", "1"): -0.12,
        ("12", "252", "2"): 0.0,
        ("508", "108", "2"): -0.08,
        ("44", "508", "1"): 0.14,
        ("106", "508", "1"): 0.12,
        ("108", "508", "1"): 0.16,
        ("252", "508", "1"): -0.18,
        ("106", "omega", ""): -0.10,
        ("44", "omega", ""): -0.04,
        ("108", "omega", ""): 0.04,
        ("252", "omega", ""): 0.10,
    }

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 8.5,
    })

    fig, ax = plt.subplots(figsize=(5.5, 3.45))

    # Draw positive-excess arcs first (background), then G_0, then negative arcs
    order = {1: 0, 0: 1, -1: 2}
    for x, y, u, eps, in_g0, sign in sorted(arcs, key=lambda t: order[t[5]]):
        rad = custom_rad.get((x, y, u), 0.08)
        if sign == 1:
            color, lw, ls, z = "#c2c7cf", 0.95, "-", 1
        elif sign == 0:
            color, lw, ls, z = "#1f2937", 1.55, "-", 3
        else:
            color, lw, ls, z = "#c0392b", 1.75, (0, (4, 2.5)), 4
        r_dst = 0.36 if y == "omega" else 0.31
        draw_arc(ax, pos[x], pos[y], rad, color, lw, ls, z, r_src=0.31, r_dst=r_dst)

    # Highlight the bottleneck arc 498 -> 106 subtly with its label eps = 49/20
    ax.text(
        4.65, 4.30, r"$\varepsilon=s^*=\frac{49}{20}$",
        fontsize=7.6, color="#6b7280", ha="center", va="bottom",
    )

    # Draw nodes
    for nid, (px, py) in pos.items():
        if nid == "omega":
            ax.add_patch(Circle((px, py), 0.36, fc="white", ec="#1a7f37", lw=1.6, zorder=6))
            ax.add_patch(Circle((px, py), 0.28, fc="white", ec="#1a7f37", lw=1.0, zorder=6))
            ax.text(px, py, r"$\omega$", fontsize=11, color="#1a7f37",
                    ha="center", va="center", zorder=7)
        else:
            reach = nodes[nid]
            fc = "white" if reach == 1 else "#f8d7da"
            ec = "#1f2937" if reach == 1 else "#b91c1c"
            ax.add_patch(Circle((px, py), 0.31, fc=fc, ec=ec, lw=1.25, zorder=6))
            ax.text(px, py, nid, fontsize=7.6, color="#111827",
                    ha="center", va="center", zorder=7)

    # Compact legend along the bottom
    handles = [
        Line2D([0], [0], color="#1f2937", lw=1.55, ls="-", label=r"$\varepsilon=0$ ($\mathcal{G}_0$)"),
        Line2D([0], [0], color="#c0392b", lw=1.75, ls="--", label=r"$\varepsilon<0$"),
        Line2D([0], [0], color="#c2c7cf", lw=1.1, ls="-", label=r"$\varepsilon>0$"),
        Line2D([0], [0], marker="o", color="none", mfc="#f8d7da", mec="#b91c1c",
               ms=7, label=r"unreachable in $\mathcal{G}_0$"),
        Line2D([0], [0], marker="o", color="none", mfc="white", mec="#1f2937",
               ms=7, label=r"reaches $\omega$ in $\mathcal{G}_0$"),
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
        ncol=3, frameon=False, fontsize=7.8, handlelength=2.0, columnspacing=1.1,
    )

    ax.set_xlim(-0.25, 8.75)
    ax.set_ylim(-0.05, 4.70)
    ax.set_aspect("equal")
    ax.axis("off")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT)
