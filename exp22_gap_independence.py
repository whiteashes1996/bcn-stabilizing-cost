"""Reverse search supporting Theorem F: no beneficial cycle => V*=J_fold=J*.

Re-checks the boundary family from exp20 and runs a small random search for
instances with no beneficial cycle yet J_fold < J* (expected: none).

Run:  python3 exp22_gap_independence.py
"""
from __future__ import annotations

import json
import random
from fractions import Fraction as F
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from exp20_counterexample import (
    A,
    analyse,
    instance,
    j_fold,
    j_star,
    largest_cis,
    reaches,
    simple_cycles,
    v_star,
)

State = int
Arc = Tuple[int, State, F]
Out = Dict[State, List[Arc]]


def has_beneficial(
    out: Out,
    Xd: Set[State],
    lam: F,
    jstar: Dict[State, Optional[F]],
    states: Sequence[State],
) -> bool:
    for cyc in simple_cycles(out, states):
        verts = [v for v, _ in cyc]
        if set(verts) <= Xd:
            continue
        ell = len(cyc)
        for k in range(ell):
            rot = cyc[k:] + cyc[:k]
            y = rot[0][0]
            jy = jstar.get(y)
            if jy is None:
                continue
            g_loop = sum(lam**j * g for j, (_, g) in enumerate(rot))
            if g_loop < (1 - lam**ell) * jy:
                return True
    return False


def random_instance(
    n: int, m: int, rng: random.Random, dens: float = 0.55
) -> Tuple[Out, Set[State]]:
    out: Out = {i: [] for i in range(n)}
    for i in range(n):
        for u in range(m):
            if rng.random() < dens:
                j = rng.randrange(n)
                g = F(rng.randint(0, 6), rng.choice([1, 2, 3]))
                out[i].append((u, j, g))
        if not out[i]:
            out[i].append((0, i, F(1)))
    k = rng.randint(1, max(1, n // 2))
    Xd = set(rng.sample(range(n), k))
    for x in Xd:
        if not any(y in Xd for _, y, _ in out[x]):
            out[x].append((m, x, F(rng.randint(0, 3))))
    return out, Xd


def main() -> None:
    results: dict = {"boundary_family": [], "random_search": {}}

    for c, expect_gap in [(F(6), True), (F(7), False), (F(8), False)]:
        rec = analyse(F(1, 2), c)
        results["boundary_family"].append(rec)
        out, Xd = instance(c)
        states = sorted(out)
        J = j_star(out, Xd, F(1, 2), states)
        Jf = j_fold(out, Xd, F(1, 2), states)
        bens = has_beneficial(out, Xd, F(1, 2), J, states)
        gap = Jf[A] is not None and J[A] is not None and Jf[A] < J[A]
        assert gap is expect_gap, (c, gap, expect_gap, Jf[A], J[A])
        if not bens:
            V = v_star(out, F(1, 2), states)
            assert V[A] == Jf[A] == J[A], (c, V[A], Jf[A], J[A])

    rng = random.Random(20260928)
    n_trials = 120
    violations = []
    checked = 0
    for t in range(n_trials):
        n = rng.randint(3, 5)
        m = rng.randint(1, 2)
        out, Xd = random_instance(n, m, rng)
        Istar = largest_cis(out, Xd)
        if not Istar:
            continue
        Vs = reaches(out, Istar, out.keys())
        if len(Vs) < 2:
            continue
        # Restrict to the feasibility basin so every policy stays on the domain.
        out_r: Out = {
            x: [(u, y, g) for (u, y, g) in out[x] if y in Vs] for x in Vs
        }
        for x in Vs:
            if not out_r[x]:
                out_r[x] = [(0, x, F(1))] if x in Istar else [(0, next(iter(Vs)), F(1))]
        states = sorted(Vs)
        lam = F(1, 2)
        J = j_star(out_r, Xd & Vs, lam, states)
        Jf = j_fold(out_r, Xd & Vs, lam, states)
        V = v_star(out_r, lam, states)
        bens = has_beneficial(out_r, Xd & Vs, lam, J, states)
        checked += 1
        if bens:
            continue
        for x in states:
            if J.get(x) is None or Jf.get(x) is None:
                continue
            if Jf[x] < J[x]:
                violations.append(
                    {"trial": t, "x": x, "V": str(V[x]), "J_fold": str(Jf[x]), "J": str(J[x])}
                )
            elif V[x] != Jf[x] or Jf[x] != J[x]:
                violations.append(
                    {
                        "trial": t,
                        "kind": "unequal",
                        "x": x,
                        "V": str(V[x]),
                        "J_fold": str(Jf[x]),
                        "J": str(J[x]),
                    }
                )

    results["random_search"] = {
        "n_trials": n_trials,
        "checked_feasible": checked,
        "violations": violations,
    }

    out_path = Path(__file__).resolve().parent / "results" / "exp22_gap_independence.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Checked feasible random instances: {checked}")
    print(f"Violations: {len(violations)}")
    if violations:
        raise SystemExit("UNEXPECTED: found candidates against Theorem F")
    print("OK: no counterexample to Theorem F.")


if __name__ == "__main__":
    main()
