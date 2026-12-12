"""Three-level counterexample for discounted *set* stabilization (paper 2, Step 1).

Independent brute-force oracle for the three quantities of the set problem
(plan: stab-min-cost-set/notes/方案/01_问题与三个量.md and 04_间隙层级与定理F.md):

    V*_lambda   unconstrained discounted value (what VI / Floyd / Madani return);
    J_fold      value of folding I*(X_d) into a weighted sink, i.e. the minimum
                discounted *simple path* cost to some z in I* plus the tail value
                V*_{X_d}(z) treated as an independent exit weight -- this is what
                transplanting paper 1's pipeline verbatim would compute;
    J*_lambda   the true value: minimum over stationary feedbacks whose closed
                loop eventually stays in X_d forever.

Everything is enumerated exactly over Fractions: policies are enumerated one by
one and evaluated in closed form on their functional graph, so no value
iteration tolerance enters.  This module deliberately shares no code with
methods.py (which is single-target only) -- it is the cross-check, not the
implementation.

Instance (states 1=a, 2=p, 3=y; X_d = {a, y}, p outside X_d):

    a --u1--> a  cost 1        y --v1--> y  cost 5
    a --u2--> p  cost 0        y --v2--> a  cost c
    p ------> y  cost 0

c = 0 is the counterexample of the plan; sweeping c gives the boundary family
of 04_间隙层级与定理F.md section 4.5, where "the cycle a->p->y->a is beneficial"
and "J_fold < J*" are literally the same inequality.

Run:  python exp20_counterexample.py
"""
from __future__ import annotations

import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

State = int
Input = int
Arc = Tuple[Input, State, F]          # (u, successor, stage cost)
Out = Dict[State, List[Arc]]
Policy = Dict[State, Arc]

A, P, Y = 1, 2, 3
NAME = {A: "a", P: "p", Y: "y"}


# --------------------------------------------------------------------------
# instance
# --------------------------------------------------------------------------
def instance(c: F) -> Tuple[Out, Set[State]]:
    """The three-state instance with y->a priced at c."""
    out: Out = {
        A: [(1, A, F(1)), (2, P, F(0))],
        P: [(1, Y, F(0))],
        Y: [(1, Y, F(5)), (2, A, F(c))],
    }
    return out, {A, Y}


# --------------------------------------------------------------------------
# largest control invariant subset of X_d
# --------------------------------------------------------------------------
def largest_cis(out: Out, Xd: Set[State]) -> Set[State]:
    """Monotone iteration X_{k+1} = {x in X_k : some admissible arc stays in X_k}."""
    cur = set(Xd)
    while True:
        nxt = {x for x in cur if any(y in cur for _, y, _ in out.get(x, []))}
        if nxt == cur:
            return cur
        cur = nxt


def reaches(out: Out, target: Set[State], states: Iterable[State]) -> Set[State]:
    """States from which target is reachable (target itself included)."""
    seen = set(target)
    changed = True
    while changed:
        changed = False
        for x in states:
            if x in seen:
                continue
            if any(y in seen for _, y, _ in out.get(x, [])):
                seen.add(x)
                changed = True
    return seen


# --------------------------------------------------------------------------
# policies and their exact closed-form values
# --------------------------------------------------------------------------
def all_policies(out: Out, domain: Sequence[State]) -> List[Policy]:
    """Every stationary feedback on `domain` (one admissible arc per state)."""
    choices = [out[x] for x in domain]
    return [dict(zip(domain, combo)) for combo in product(*choices)]


def _orbit(pol: Policy, x: State) -> Tuple[List[State], int]:
    """Orbit of x under pol as (path, i) with path[i:] the terminal cycle."""
    path: List[State] = []
    index: Dict[State, int] = {}
    cur = x
    while cur not in index:
        index[cur] = len(path)
        path.append(cur)
        cur = pol[cur][1]
    return path, index[cur]


def terminal_cycle(pol: Policy, x: State) -> List[State]:
    path, i = _orbit(pol, x)
    return path[i:]


def policy_values(pol: Policy, lam: F, domain: Iterable[State]) -> Dict[State, F]:
    """Exact value of pol at every state: cycle in closed form, trees by back
    substitution.  No iteration, no tolerance."""
    val: Dict[State, F] = {}
    for x in domain:
        if x in val:
            continue
        path, i = _orbit(pol, x)
        cyc = path[i:]
        ell = len(cyc)
        g_loop = F(0)
        for j, v in enumerate(cyc):
            g_loop += lam ** j * pol[v][2]
        v_cyc = g_loop / (1 - lam ** ell)
        val[cyc[0]] = v_cyc
        # rest of the cycle: rotate
        for k in range(1, ell):
            g_rot = F(0)
            for j in range(ell):
                g_rot += lam ** j * pol[cyc[(k + j) % ell]][2]
            val[cyc[k]] = g_rot / (1 - lam ** ell)
        for k in range(i - 1, -1, -1):
            val[path[k]] = pol[path[k]][2] + lam * val[path[k + 1]]
    return val


# --------------------------------------------------------------------------
# the three quantities
# --------------------------------------------------------------------------
def v_star(out: Out, lam: F, states: Sequence[State]) -> Dict[State, F]:
    """Unconstrained discounted value: min over all stationary policies.  On a
    deterministic system stationary policies suffice, so this is V*_lambda."""
    best: Dict[State, Optional[F]] = {x: None for x in states}
    for pol in all_policies(out, states):
        val = policy_values(pol, lam, states)
        for x in states:
            if best[x] is None or val[x] < best[x]:
                best[x] = val[x]
    return {x: v for x, v in best.items() if v is not None}


def j_star(out: Out, Xd: Set[State], lam: F, states: Sequence[State]) -> Dict[State, Optional[F]]:
    """True value: min over stationary feedbacks that are proper at x, i.e. whose
    terminal cycle from x lies inside X_d."""
    best: Dict[State, Optional[F]] = {x: None for x in states}
    for pol in all_policies(out, states):
        val = policy_values(pol, lam, states)
        for x in states:
            if not set(terminal_cycle(pol, x)) <= Xd:
                continue
            if best[x] is None or val[x] < best[x]:
                best[x] = val[x]
    return best


def stay_value(out: Out, Xd: Set[State], lam: F) -> Dict[State, F]:
    """V*_{X_d}: optimal discounted value of staying inside X_d forever.  Computed
    by brute force over policies on I*(X_d) using only arcs that stay in I*."""
    I = sorted(largest_cis(out, Xd))
    sub: Out = {x: [(u, y, g) for u, y, g in out[x] if y in I] for x in I}
    best: Dict[State, Optional[F]] = {x: None for x in I}
    for pol in all_policies(sub, I):
        val = policy_values(pol, lam, I)
        for x in I:
            if best[x] is None or val[x] < best[x]:
                best[x] = val[x]
    return {x: v for x, v in best.items() if v is not None}


def simple_paths_disc(out: Out, src: State, lam: F) -> List[Tuple[F, int, State]]:
    """All admissible simple paths from src, with the discounted cost prefix
    sum_{t<r} lam^t g_t, returned as (cost, r, endpoint)."""
    acc: List[Tuple[F, int, State]] = []

    def walk(x: State, used: Set[State], cost: F, r: int) -> None:
        acc.append((cost, r, x))
        for _, y, g in out.get(x, []):
            if y in used:
                continue
            walk(y, used | {y}, cost + lam ** r * g, r + 1)

    walk(src, {src}, F(0), 0)
    return acc


def j_fold(out: Out, Xd: Set[State], lam: F, states: Sequence[State]) -> Dict[State, Optional[F]]:
    """min over simple paths x -> z in I* of  cost(path) + lam^r * V*_{X_d}(z).
    The quantity paper 1's pipeline computes after folding I* into a sink."""
    stay = stay_value(out, Xd, lam)
    res: Dict[State, Optional[F]] = {}
    for x in states:
        best: Optional[F] = None
        for cost, r, z in simple_paths_disc(out, x, lam):
            if z not in stay:
                continue
            cand = cost + lam ** r * stay[z]
            if best is None or cand < best:
                best = cand
        res[x] = best
    return res


# --------------------------------------------------------------------------
# beneficial cycles (set version: cycle NOT contained in X_d)
# --------------------------------------------------------------------------
def simple_cycles(out: Out, states: Sequence[State]) -> List[List[Tuple[State, F]]]:
    """All simple cycles as lists of (state, cost of the outgoing arc used)."""
    found: List[List[Tuple[State, F]]] = []

    def walk(start: State, x: State, path: List[Tuple[State, F]], used: Set[State]) -> None:
        for _, y, g in out.get(x, []):
            if y == start:
                found.append(path + [(x, g)])
            elif y not in used and y > start:      # canonical: smallest state first
                walk(start, y, path + [(x, g)], used | {y})

    for s in states:
        walk(s, s, [], {s})
    return found


def beneficial_cycles(
    out: Out, Xd: Set[State], lam: F, jstar: Dict[State, Optional[F]], states: Sequence[State]
) -> List[Tuple[List[str], F, F]]:
    """Cycles not contained in X_d with g_loop < (1 - lam^ell) J*(y) at some y on
    them.  Returns (cycle names, g_loop, tightest threshold)."""
    hits = []
    for cyc in simple_cycles(out, states):
        verts = [v for v, _ in cyc]
        if set(verts) <= Xd:
            continue                     # a legitimate terminal cycle, not beneficial
        ell = len(cyc)
        for k in range(ell):
            rot = cyc[k:] + cyc[:k]
            y = rot[0][0]
            jy = jstar.get(y)
            if jy is None:
                continue
            g_loop = sum(lam ** j * g for j, (_, g) in enumerate(rot))
            if g_loop < (1 - lam ** ell) * jy:
                hits.append(([NAME[v] for v, _ in rot], g_loop, (1 - lam ** ell) * jy))
                break
    return hits


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def analyse(lam: F, c: F) -> dict:
    out, Xd = instance(c)
    states = sorted(out)
    I = largest_cis(out, Xd)
    Vs = reaches(out, I, states)
    assert Vs == set(states), (Vs, states)

    stay = stay_value(out, Xd, lam)
    v = v_star(out, lam, states)
    jf = j_fold(out, Xd, lam, states)
    js = j_star(out, Xd, lam, states)
    ben = beneficial_cycles(out, Xd, lam, js, states)

    # hierarchy V* <= J_fold <= J* must hold everywhere
    for x in states:
        assert jf[x] is not None and js[x] is not None, x
        assert v[x] <= jf[x] <= js[x], (NAME[x], v[x], jf[x], js[x])

    # theorem F on this instance: no beneficial cycle => all three coincide
    if not ben:
        for x in states:
            assert v[x] == jf[x] == js[x], (NAME[x], v[x], jf[x], js[x])

    return {
        "lambda": str(lam),
        "c": str(c),
        "I_star": [NAME[x] for x in sorted(I)],
        "stay": {NAME[x]: str(stay[x]) for x in sorted(stay)},
        "V_star": {NAME[x]: str(v[x]) for x in states},
        "J_fold": {NAME[x]: str(jf[x]) for x in states},
        "J_star": {NAME[x]: str(js[x]) for x in states},
        "beneficial": [
            {"cycle": names, "g_loop": str(gl), "threshold": str(th)} for names, gl, th in ben
        ],
        "gap_fold_vs_star_at_a": str(js[A] - jf[A]),
    }


def show(rec: dict) -> None:
    print(
        f"  lambda={rec['lambda']:>4}  c={rec['c']:>2}"
        f"   V*(a)={rec['V_star']['a']:>10}"
        f"   J_fold(a)={rec['J_fold']['a']:>10}"
        f"   J*(a)={rec['J_star']['a']:>8}"
        f"   beneficial={'yes' if rec['beneficial'] else 'no ':>3}"
    )


def main() -> None:
    records = []

    print("Base counterexample (c = 0, lambda = 1/2), expected 0 < 1/4 < 2")
    base = analyse(F(1, 2), F(0))
    show(base)
    assert base["V_star"]["a"] == "0", base["V_star"]["a"]
    assert base["J_fold"]["a"] == "1/4", base["J_fold"]["a"]
    assert base["J_star"]["a"] == "2", base["J_star"]["a"]
    assert base["I_star"] == ["a", "y"], base["I_star"]
    assert base["stay"] == {"a": "2", "y": "1"}, base["stay"]
    records.append(base)

    print("\nBoundary family at lambda = 1/2: c = 6 open, c = 7 tight, c = 8 closed")
    expect = {6: ("7/4", True), 7: ("2", False), 8: ("2", False)}
    for c in (6, 7, 8):
        rec = analyse(F(1, 2), F(c))
        show(rec)
        jf_exp, ben_exp = expect[c]
        assert rec["J_fold"]["a"] == jf_exp, (c, rec["J_fold"]["a"], jf_exp)
        assert rec["J_star"]["a"] == "2", (c, rec["J_star"]["a"])
        assert bool(rec["beneficial"]) is ben_exp, (c, rec["beneficial"])
        records.append(rec)

    print("\nDiscount sweep at c = 0 (zero-cost cycle: beneficial for every lambda)")
    for lam in (F(1, 4), F(1, 2), F(3, 4), F(9, 10)):
        rec = analyse(lam, F(0))
        show(rec)
        records.append(rec)

    print("\nDiscount sweep at c = 6 (all three strict: V* < J_fold < J*)")
    for lam in (F(1, 4), F(1, 2), F(3, 4), F(9, 10)):
        rec = analyse(lam, F(6))
        show(rec)
        records.append(rec)

    outdir = Path(__file__).with_name("results")
    outdir.mkdir(exist_ok=True)
    path = outdir / "exp20_counterexample.json"
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAll assertions passed; {len(records)} records written to {path}")


if __name__ == "__main__":
    main()
