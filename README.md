# Discounted Stabilizing Cost for Boolean Control Networks

Companion code for the paper on computing the **discounted minimum stabilizing cost** for Boolean control networks (BCNs): the master pipeline (reachability restriction, condensation, folding, label-correcting on benign SCCs, beneficial-cycle detection, `SolveCore`, and feedback recovery).

Paper manuscript repository (private): `whiteashes1996/stab-min-cost`.

## Repository layout

```
.
├── methods.py             # Reference Python library (exact Fraction / float64)
├── core_solver.py         # Earlier solver used by exp1–exp13
├── folded_uniform.py      # Uniform-optimality helpers
├── verify_uniform.py      # Uniform-optimality checks
├── verify_reductions.py   # Reduction checks
├── verify_W_ara.py        # Ara stage-cost verification
├── exp14_ex1_n4.py        # Example 1: 16-state full pipeline (exact arithmetic)
├── exp16_ex2_real.py      # Example 2: six literature networks
├── exp17_*.py             # Example 3: C++ ↔ Python cross-check and plots
├── exp19_lambda_bc_scan.py
├── exp20_uniform.py
├── exp21_*.py             # Uniform optimality on real / exact MCC
├── exp22_tightness_search.py
├── exp23_joint_feedback.py
├── cpp/                   # C++ port of the pipeline (scalability)
├── networks/              # Literature network transition tables
├── results/               # Cached numerical outputs used in the paper
├── figure_scripts/        # Scripts that draw manuscript figures
├── legacy_figures/        # Older figure assets no longer in the manuscript tree
├── adaptive_solveeasy/    # Side study: adaptive SolveEasy runtime / discount
└── requirements.txt
```

## Requirements

- Python 3.11+ (paper timings: Python 3.14 on Apple M4)
- C++20 compiler (`clang++` or `g++`) for `cpp/`
- Optional: CBC via PuLP for the MILP oracle in `exp16`

```bash
pip install -r requirements.txt
```

## Reproducibility & conventions

- **Self-contained networks:** all six literature models (`apoptosis`, `lambda_switch`, `ara_operon`, `mammalian_cc`, `lac_operon`, `t_lgl`) are bundled under `networks/` with provenance headers and SHA-256 transition-matrix checksums; no files outside this repository are required.
- **Target absorption & tie-breaking:** all experiments enforce $C_u(x_e)=\{u_e\}$ prior to SCC condensation and break deterministic action ties by smallest admissible input index.
- **Numeric tolerances:** exact rational runs use `methods.exact()` ($\tau=0$); floating-point runs use `methods.floating(1e-9)` (`-std=c++20 -O2 -DNDEBUG -ffp-contract=off` in C++) with normalized accepted/rejected/Bellman residual diagnostics (`Remark 4.5`).

## Quick start

```bash
# End-to-end verification suite (Problem 2.3 single-source recovery, Algorithm 4.2,
# target absorption, self-loop ablation, Remark 4.5 diagnostics, arbitrary-depth sharpness)
python3 -B verify_review_fixes.py

# Example 5.1 (exact rationals; writes results/exp14_ex1_n4.*)
python3 exp14_ex1_n4.py

# Example 5.2 (six literature networks, self-loop ablation, MILP comparisons)
python3 exp16_ex2_real.py

# Section 5.3 joint-feedback benchmarks, lambda sweep, and Fig. 6
python3 exp23_joint_feedback.py
python3 figure_scripts/draw_joint_lambda.py results/exp23_joint_lambda.pdf
python3 figure_scripts/draw_joint_G0.py results/exp23_joint_G0.pdf

# C++ build, 5298-assertion Python<->C++ cross-check, scalability benchmark, and Fig. 5
make -C cpp all debug
python3 exp17_crosscheck.py
./cpp/run_bench.sh
python3 exp17_plots.py
python3 figure_scripts/draw_perf_scale.py results/exp17_perf_scale.pdf
```

Legacy scripts `exp1`–`exp13` and `run_all.py` remain for earlier drafts. The paper’s Illustrative Examples section corresponds mainly to **exp14 / exp16 / exp17 / exp23**.

## Citation

If you use this code, please cite the accompanying paper (link TBA).

## License

MIT
