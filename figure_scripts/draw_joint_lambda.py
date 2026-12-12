"""Draw Fig. 6 (figures/joint_lambda.pdf) for Section 5.3.

Reads bcn-stabilizing-cost/results/exp23_lambda_sweep.csv and
exp23_thresholds.txt, and outputs a publication-quality two-panel figure:
  - Top panel: network-wide gap count (V_lambda* < J_lambda*) and count of
    states in component B that fail to reach omega in G_0(B).
  - Bottom panel: maximum uniform excess over V_s of the feedback returned by
    Algorithm 2.
Vertical threshold lines mark lambda_joint(B), lambda_bc(B), and lambda_bc(H).
"""
from __future__ import annotations

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CSV_PATH = os.path.join(REPO, "results", "exp23_lambda_sweep.csv")
DEFAULT_OUT = os.path.join(
    os.path.dirname(REPO), "stab-min-cost", "figures", "joint_lambda.pdf"
)


def load_rows():
    rows_b = []
    lam_h_lo = lam_h_hi = None
    lam_b_bc_lo = lam_b_bc_hi = None
    lam_b_jt_lo = lam_b_jt_hi = None

    with open(CSV_PATH, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            inst = r["instance"]
            note = r["note"]
            lam = float(r["lam"])
            if inst == "example1-B":
                rows_b.append((
                    lam,
                    int(r["gap"]),
                    int(r["n_unreach"]),
                    float(r["max_excess_global_float"]),
                    note,
                ))
                if note == "lambda_bc-lo":
                    lam_b_bc_lo = lam
                elif note == "lambda_bc-hi":
                    lam_b_bc_hi = lam
                elif note == "lambda_joint-lo":
                    lam_b_jt_lo = lam
                elif note == "lambda_joint-hi":
                    lam_b_jt_hi = lam
            elif inst == "example1-H":
                if note == "lambda_bc-lo":
                    lam_h_lo = lam
                elif note == "lambda_bc-hi":
                    lam_h_hi = lam

    # Insert exact H threshold points so the step jump 6 -> 0 sits at lambda_bc(H).
    if lam_h_lo is not None and lam_h_hi is not None:
        rows_b.append((lam_h_lo, 6, 0, 0.0, "h_lo"))
        rows_b.append((lam_h_hi, 0, 0, 0.0, "h_hi"))

    rows_b.sort(key=lambda t: t[0])
    return rows_b, (
        0.5 * (lam_b_jt_lo + lam_b_jt_hi),
        0.5 * (lam_b_bc_lo + lam_b_bc_hi),
        0.5 * (lam_h_lo + lam_h_hi),
    )


def main(out_path: str = DEFAULT_OUT):
    rows, (lam_jt_b, lam_bc_b, lam_bc_h) = load_rows()

    lams = [r[0] for r in rows]
    gaps = [r[1] for r in rows]
    unreach = [r[2] for r in rows]
    excess = [r[3] for r in rows]

    # Grid-only samples for markers so bracket endpoints do not clutter markers.
    grid_rows = [r for r in rows if r[4] == "grid"]
    g_lams = [r[0] for r in grid_rows]
    g_gaps = [r[1] for r in grid_rows]
    g_unreach = [r[2] for r in grid_rows]
    g_exc = [r[3] for r in grid_rows]

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
    })

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(5.2, 3.9), sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.14},
    )

    c_gap = "#1f5a99"
    c_unr = "#c0392b"
    c_exc = "#1a7f37"
    c_jt = "#c0392b"
    c_bc_b = "#d97706"
    c_bc_h = "#555555"

    # Light shaded band showing the separation window [lam_jt_b, lam_bc_b]
    for ax in (ax1, ax2):
        ax.axvspan(lam_jt_b, lam_bc_b, color="#fde68a", alpha=0.55, zorder=0)
        ax.axvline(lam_jt_b, color=c_jt, ls="--", lw=1.0, zorder=1)
        ax.axvline(lam_bc_b, color=c_bc_b, ls=":", lw=1.2, zorder=1)
        ax.axvline(lam_bc_h, color=c_bc_h, ls="-.", lw=1.0, zorder=1)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5, zorder=0)

    # Top panel: counts (piecewise constant step curves)
    ax1.step(lams, gaps, where="post", color=c_gap, lw=1.6,
             label=r"gap states ($V_\lambda^*<J_\lambda^*$)", zorder=3)
    ax1.plot(g_lams, g_gaps, "o", color=c_gap, ms=3.2, zorder=4)

    ax1.step(lams, unreach, where="post", color=c_unr, lw=1.6,
             label=r"$B$ states missing $\omega$ in $\mathcal{G}_0(B)$", zorder=3)
    ax1.plot(g_lams, g_unreach, "s", color=c_unr, ms=3.2, zorder=4)

    ax1.set_ylabel("state count")
    ax1.set_ylim(-0.7, 11.8)
    ax1.set_yticks([0, 3, 6, 10])
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92,
               edgecolor="#cccccc")

    # Clean threshold annotations in top panel (well separated from legend)
    ax1.annotate(
        r"$\lambda_{\mathrm{joint}}(B)$",
        xy=(lam_jt_b, 7.6), xytext=(0.24, 7.6),
        fontsize=8.3, color=c_jt, va="center", ha="right",
        arrowprops=dict(arrowstyle="->", color=c_jt, lw=0.8),
    )
    ax1.annotate(
        r"$\lambda_{\mathrm{bc}}(B)$",
        xy=(lam_bc_b, 3.6), xytext=(0.48, 3.6),
        fontsize=8.3, color=c_bc_b, va="center", ha="left",
        arrowprops=dict(arrowstyle="->", color=c_bc_b, lw=0.8),
    )
    ax1.annotate(
        r"$\lambda_{\mathrm{bc}}(H)$",
        xy=(lam_bc_h, 3.6), xytext=(0.82, 3.6),
        fontsize=8.3, color=c_bc_h, va="center", ha="left",
        arrowprops=dict(arrowstyle="->", color=c_bc_h, lw=0.8),
    )

    # Bottom panel: max uniform excess
    # Split curve cleanly at the discontinuity lam_jt_b
    left_pts = [(l, e) for l, _, _, e, _ in rows if l <= lam_jt_b]
    right_pts = [(l, e) for l, _, _, e, _ in rows if l >= lam_jt_b]
    ax2.plot([p[0] for p in left_pts], [p[1] for p in left_pts],
             color=c_exc, lw=1.6, zorder=3,
             label=r"$\mathrm{Exc}(K_0)$ over $\mathcal{V}_s$")
    ax2.plot([p[0] for p in right_pts], [p[1] for p in right_pts],
             color=c_exc, lw=1.6, zorder=3)
    # Vertical drop indicator at discontinuity
    ax2.plot([lam_jt_b, lam_jt_b], [left_pts[-1][1], 0.0],
             color=c_exc, lw=1.0, ls=":", zorder=2)
    ax2.plot(g_lams, g_exc, "^", color=c_exc, ms=3.5, zorder=4)

    ax2.set_xlabel(r"discount factor $\lambda$")
    ax2.set_ylabel("max excess")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-0.08, 1.24)
    ax2.set_yticks([0.0, 0.5, 1.0])
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92,
               edgecolor="#cccccc")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT)
