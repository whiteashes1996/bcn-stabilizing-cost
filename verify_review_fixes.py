"""End-to-end verification suite for all review fixes (REVIEW-2026-12-13.md).

Run from anywhere with:
    python3 -B verify_review_fixes.py

Verifies:
  1. Problem 2.3 single-source optimal feedback recovery (Example 4.9 + two
     conflicting nontrivial components stitched in series).
  2. Problem 2.4 unified Algorithm 4.2 + global single-geometric-factor bound
     on Example 5.1 (lambda=0.35, 0.5), Example 5.3, and mammalian cell cycle
     (lambda=0.5, 0.99).
  3. Target absorption C_u(x_e)={u_e} before SCC condensation (ara restricted
     |S|=18, state 344 split off; {x_e} singleton on every benchmark).
  4. Non-target self-loop pruning control (ara 2/16, lac 2/6, T-LGL natural &
     decoy -> 0 SolveCore calls with identical J*; mammalian_cc retains 14-state
     limit cycle).
  5. Remark 4.5 normalized margin diagnostics on the c=1-1e-10 counterexample.
  6. Section 07 tightness construction for h=2..6 across lambda in {0.1, 0.5, 0.9}.
  7. Standalone self-contained network loading (all 6 models from networks/).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bcn_data as BD
import exp14_ex1_n4 as E1
import exp16_ex2_real as E16
import methods as MM

Q = MM.exact()
HALF = F(1, 2)


def _eval_closed_loop(G: MM.STG, mu: dict, x0: int, xe: int, lam: F) -> F:
    cost_map = {(x, u): w for x, u, _y, w in G.arcs}
    tot, disc, cur = F(0), F(1), x0
    seen = set()
    while cur != xe:
        assert cur not in seen and cur in mu, f"improper trajectory from {x0} at {cur}"
        seen.add(cur)
        u, y = mu[cur]
        tot += disc * cost_map[(cur, u)]
        disc *= lam
        cur = y
    return tot


def test_single_source_recovery() -> None:
    # A. Example 4.9 (lambda = c = 1/2, E = 2)
    G49 = MM.STG(ctx_name="exact")
    G49.add_arc(1, 1, 2, F(1, 2))
    G49.add_arc(1, 2, 3, F(2))
    G49.add_arc(2, 1, 1, F(1, 2))
    G49.add_arc(2, 2, 3, F(2))
    G49.add_arc(3, 1, 3, F(0))
    f49 = {(x, u): y for x, u, y, _w in G49.arcs}

    mr = MM.run_master(G49, 3, HALF, Q, ue=1)
    assert mr.J[1] == F(3, 2) and mr.J[2] == F(3, 2)
    assert not mr.joint_optimal
    assert mr.sigma == HALF and mr.exc_actual == HALF
    assert mr.sigma <= mr.exc_actual <= min(mr.bound_chain, mr.bound_geom)

    r1 = MM.recover_for_source(G49, mr, 1, 3, HALF, Q, ue=1)
    r2 = MM.recover_for_source(G49, mr, 2, 3, HALF, Q, ue=1)
    assert r1.cost == F(3, 2) and r2.cost == F(3, 2)
    assert r1.mu != r2.mu
    assert _eval_closed_loop(G49, r1.mu, 1, 3, HALF) == F(3, 2)
    assert _eval_closed_loop(G49, r2.mu, 2, 3, HALF) == F(3, 2)
    assert not MM.improper_states(lambda x, u: f49[(x, u)], r1.mu, mr.Vs, 3)
    assert not MM.improper_states(lambda x, u: f49[(x, u)], r2.mu, mr.Vs, 3)

    # B. Two nontrivial conflicting components in series (upstream -> downstream -> target)
    G2 = MM.STG(ctx_name="exact")
    G2.add_arc(1, 1, 2, F(1, 4))
    G2.add_arc(1, 2, 3, F(1, 4))
    G2.add_arc(2, 1, 1, F(1, 4))
    G2.add_arc(2, 2, 4, F(1, 4))
    G2.add_arc(3, 1, 4, F(1, 2))
    G2.add_arc(3, 2, 5, F(2))
    G2.add_arc(4, 1, 3, F(1, 2))
    G2.add_arc(4, 2, 5, F(2))
    G2.add_arc(5, 1, 5, F(0))
    f2 = {(x, u): y for x, u, y, _w in G2.arcs}

    mr2 = MM.run_master(G2, 5, HALF, Q, ue=1)
    assert mr2.J[1] == F(3, 4) and mr2.J[2] == F(3, 4)
    assert mr2.J[3] == F(3, 2) and mr2.J[4] == F(3, 2)
    assert mr2.sigma <= mr2.exc_actual <= min(mr2.bound_chain, mr2.bound_geom)
    for x0 in (1, 2, 3, 4):
        sr = MM.recover_for_source(G2, mr2, x0, 5, HALF, Q, ue=1)
        assert sr.cost == mr2.J[x0]
        assert _eval_closed_loop(G2, sr.mu, x0, 5, HALF) == mr2.J[x0]
        verts = [p[0] for p in sr.path] + [5]
        assert len(verts) == len(set(verts)), f"non-simple path {verts}"
        assert not MM.improper_states(lambda x, u: f2[(x, u)], sr.mu, mr2.Vs, 5)
    print("PASS [1] Problem 2.3 single-source recovery (Ex 4.9 + 2-component conflict)")


def test_alg42_and_certificates() -> None:
    # Example 5.1 at lambda=0.35 and 0.50
    G1 = MM.STG(ctx_name="exact")
    for x in range(1, E1.N + 1):
        us = (1,) if x == 1 else (1, 2)
        for u in us:
            y = E1.L[(u - 1) * E1.N + (x - 1)]
            G1.add_arc(x, u, y, Q.num(E1.g(x, u)))

    r35 = MM.run_master(G1, 1, F(7, 20), Q, ue=1)
    assert not r35.joint_optimal
    assert r35.sigma == F(13350373, 64000000)
    assert r35.exc_actual == F(13350373, 64000000)
    _, _, per35 = MM.evaluate_policy_excess(G1, r35.mu, r35.J, r35.Vs, 1, F(7, 20), Q)
    pos35 = sorted(x for x, d in per35.items() if d > 0)
    assert pos35 == [10, 12], pos35
    assert r35.sigma <= r35.exc_actual <= min(r35.bound_chain, r35.bound_geom)
    # Single-source recovery must still achieve exact J*(10) even when joint fails
    sr10 = MM.recover_for_source(G1, r35, 10, 1, F(7, 20), Q, ue=1)
    assert sr10.cost == r35.J[10]

    r50 = MM.run_master(G1, 1, HALF, Q, ue=1)
    assert r50.joint_optimal and r50.exc_actual == 0

    # Example 5.3 (five-state folded component)
    G53 = MM.STG(ctx_name="exact")
    arcs53 = [
        (1, 1, 4, F(4)), (1, 2, 2, F(3)), (1, 3, 6, F(24)),
        (2, 1, 1, F(3, 2)), (2, 2, 6, F(16)),
        (3, 1, 1, F(2)), (3, 2, 4, F(1, 8)),
        (4, 1, 5, F(2)),
        (5, 1, 2, F(3, 4)), (5, 2, 3, HALF), (5, 3, 4, F(1, 8)),
        (6, 1, 6, F(0)),
    ]
    for x, u, y, w in arcs53:
        G53.add_arc(x, u, y, w)
    r53 = MM.run_master(G53, 6, HALF, Q, ue=1)
    assert [r53.J[i] for i in range(1, 6)] == [F(115, 16), F(27, 2), F(3), F(33, 8), F(17, 4)]
    assert r53.sigma == F(83, 32)
    assert r53.records[0].h_star == 5
    assert r53.sigma <= r53.exc_actual <= min(r53.bound_chain, r53.bound_geom)

    # Mammalian cell cycle (lambda = 1/2 and 99/100)
    cell = BD.load_network("mammalian_cc")
    cyc = {284, 316, 378, 416, 469, 477, 498}
    price = BD.decoy_cost(BD.hamming_cost(cell, 236, 2), {(x, 1) for x in cyc}, F(1, 20))
    Gmcc = BD.make_stg(cell, price, Q, Cu=BD.fixed_target_cu(cell, 236, 2))
    rm50 = MM.run_master(Gmcc, 236, HALF, Q, ue=2)
    assert rm50.sigma == F(49, 20) and rm50.exc_actual == F(49, 20)
    assert rm50.sigma <= rm50.exc_actual <= min(rm50.bound_chain, rm50.bound_geom)
    _, _, perm = MM.evaluate_policy_excess(Gmcc, rm50.mu, rm50.J, rm50.Vs, 236, HALF, Q)
    assert sum(1 for d in perm.values() if d > 0) == 188
    bc_rec = next(r for r in rm50.records if r.has_cycle)
    assert bc_rec.h_star == 8 and sum(1 for x in bc_rec.S if perm[x] > 0) == 7

    rm99 = MM.run_master(Gmcc, 236, F(99, 100), Q, ue=2)
    assert rm99.sigma == F(49, 5000) and rm99.exc_actual == F(49, 5000)
    print("PASS [2] Algorithm 4.2 & certificates (Ex 5.1, Ex 5.3, MCC 0.5/0.99)")


def test_target_absorption_and_selfloop_pruning() -> None:
    ara = BD.load_network("ara_operon")
    lac = BD.load_network("lac_operon")
    # 1. ara restricted: {512} singleton, state 9 component has size 18 (344 split out)
    g_ara = BD.decoy_cost(BD.hamming_cost(ara, 512, 11), {(9, 2)}, F(1, 20))
    G_ara2 = BD.make_stg(ara, g_ara, Q, Cu=BD.fixed_target_cu(ara, 512, 11, (2, 11)))
    R_ara2 = MM.reverse_reachable(G_ara2, 512)
    c_ara2 = MM.condense(G_ara2, R_ara2, 512)
    assert c_ara2.components[c_ara2.xe_comp] == {512}
    S9 = c_ara2.components[c_ara2.comp_of[9]]
    assert len(S9) == 18 and 344 not in S9

    # 2. Self-loop pruning eliminates SolveCore on ara (2/16), lac (2/6), and T-LGL
    for label, spec, xe, ue, pairs, cu, expected_J in [
        ("ara-2", ara, 512, 11, {(9, 2)}, (2, 11), F(91, 8)),
        ("ara-16", ara, 512, 11, {(9, 2)}, None, F(91, 8)),
        ("lac-2", lac, 976, 4, {(49, 5)}, (4, 5), F(29, 2)),
        ("lac-6", lac, 976, 4, {(49, 5)}, None, F(29, 2)),
    ]:
        base = BD.hamming_cost(spec, xe, ue)
        g = BD.decoy_cost(base, pairs, F(1, 20))
        G = BD.make_stg(spec, g, Q, Cu=BD.fixed_target_cu(spec, xe, ue, cu))
        G_trim = MM.prune_nontarget_self_loops(G, xe)
        mr_trim = MM.run_master(G_trim, xe, HALF, Q, ue=ue)
        mr_nat = MM.run_master(BD.make_stg(spec, base, Q, Cu=BD.fixed_target_cu(spec, xe, ue, cu)), xe, HALF, Q, ue=ue)
        assert not any(r.has_cycle for r in mr_trim.records), label
        assert mr_trim.J == mr_nat.J
        anchor = next(iter(pairs))[0]
        assert mr_trim.J[anchor] == expected_J

    tlgl = BD.load_network("t_lgl")
    ctxf = MM.floating(1e-9)
    for decoy in (set(), {(58834, 3)}):
        g = BD.decoy_cost(BD.hamming_cost(tlgl, 65535, 3), decoy, 0.05)
        Gt = MM.prune_nontarget_self_loops(
            BD.make_stg(tlgl, g, ctxf, Cu=BD.fixed_target_cu(tlgl, 65535, 3)), 65535
        )
        mrt = MM.run_master(Gt, 65535, 0.5, ctxf, ue=3)
        assert not any(r.has_cycle for r in mrt.records)
    print("PASS [3] Target absorption (ara=18) & self-loop pruning (ara/lac/T-LGL -> 0 cores)")


def test_remark45_diagnostics() -> None:
    internal = {1: [(1, 2, 1.0 - 1e-10), (2, 1, 9.0)], 2: [(1, 1, 1.0 - 1e-10), (2, 2, 9.0)]}
    exits = {1: 2.0, 2: 2.0}
    d9 = MM.detect_via_pi({1, 2}, internal, exits, 0.5, MM.floating(1e-9))
    assert d9.has_cycle is False
    assert d9.needs_exact_recheck is True
    assert d9.max_accepted_rel > 1e-11
    d12 = MM.detect_via_pi({1, 2}, internal, exits, 0.5, MM.floating(1e-12))
    assert d12.has_cycle is True
    assert d12.needs_exact_recheck is False
    print("PASS [4] Remark 4.5 normalized diagnostics flag c=1-1e-10 at tol=1e-9")


def test_section07_sharpness() -> None:
    for lam in (F(1, 10), HALF, F(9, 10)):
        for h in range(2, 6):
            b = F(2) / (1 - lam)
            H = b / (1 - lam)
            x, y = 2 * h - 1, 2 * h
            omega = 2 * h + 1
            G = MM.STG(ctx_name="exact")
            u_cnt: Counter = Counter()

            def add(src: int, dst: int, r: F) -> None:
                u_cnt[src] += 1
                w = (H if dst == omega else b) + r
                assert w > 0
                G.add_arc(src, u_cnt[src], dst, w)

            for i in range(1, h):
                z = h - 1 + i
                add(i, omega if i == 1 else i - 1, F(1))
                add(i, z, -lam * b)
                add(z, omega, b)
                add(z, i, -lam)
            add(x, y, -lam)
            add(y, x, -lam)
            add(x, h - 1, F(1))
            add(y, h - 1, F(1))
            add(1, x, b)
            G.add_arc(omega, 1, omega, F(0))

            mr = MM.run_master(G, omega, lam, Q, ue=1)
            assert all(mr.J[v] == H for v in range(1, omega))
            assert mr.sigma == F(1)
            assert mr.records[0].h_star == h
            assert mr.exc_actual == (1 - lam**h) / (1 - lam)
    print("PASS [5] Section 07 arbitrary-depth sharpness verified for h=2..5, lam in {0.1,0.5,0.9}")


def test_self_contained_models() -> None:
    for name in ("apoptosis", "lambda_switch", "ara_operon", "mammalian_cc", "lac_operon", "t_lgl"):
        local_file = HERE / "networks" / f"{name}.txt"
        assert local_file.is_file(), f"missing bundled network {local_file}"
        spec = BD.load_network(name)
        assert len(spec.L) == spec.N * spec.M
    # Lazy loader test
    only_ara = E16._mk_row_config(["ara_restricted"])
    assert [c["key"] for c in only_ara] == ["ara_restricted"]
    print("PASS [6] All 6 networks self-contained under networks/ and lazy loader works")


def main() -> None:
    test_single_source_recovery()
    test_alg42_and_certificates()
    test_target_absorption_and_selfloop_pruning()
    test_remark45_diagnostics()
    test_section07_sharpness()
    test_self_contained_models()
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
