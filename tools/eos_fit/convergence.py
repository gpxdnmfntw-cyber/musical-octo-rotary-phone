#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Convergence study of the IF97 surrogate tables: error against degree and against patch count.

    python convergence.py [--out data/eos/convergence_report.txt] [--n 2000]

1. Degree study: every patch of the T3 layout, both candidates, square degrees N = 8, 12, ..., 36,
   errors on the common claimed-domain state set of the patch (verify.sample_claimed). Reports the
   smallest N meeting every T3 section 7 row and compares it with layout.DEGREES.
2. Patch-count study: the region-1 liquid domain 273.16-605 K (single-equation zone) covered by a
   chain of k = 1, 2, 4 region-1 patches of equal temperature length with 30 K blend bands (the band
   width of the T3 layout), N = 8 ... 24, errors over the whole region-1 claimed domain (pure and
   blend zones).
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

import cheb
import if97src as S
import layout as LY
import verify as V
from model import ORDER, Phase

ROOT = pathlib.Path(__file__).resolve().parents[2]
NS = (8, 12, 16, 20, 24, 28, 32, 36)
COLS = ("T", "p_rel", "c2_rel", "cv_rel", "g_tol", "d3", "psi")


def single(P, kind):
    return Phase(P.name, kind, "z", [P], [], cheb.weight_array(ORDER))


def row(e):
    return " ".join(f"{e[k]:9.2e}" for k in COLS)


def degree_study(n, log):
    minimal = {}
    for kind in ("A", "B"):
        for name in LY.PATCHES:
            ref = V.sample_claimed(name, n, np.random.default_rng(1))
            log(f"[{kind}] {name}  ({ref['rho'].size} states)   N        " + " ".join(f"{c:>9s}" for c in COLS)
                + "  meets  tail_X    tail_u")
            nmin = None
            for N in NS:
                P = LY.make_patch(name, kind)
                LY.fit_patch(P, kind, N)
                e = V.errors(V.evaluate(single(P, kind), ref), ref, kind)
                ok = V.meets(e)
                tx, tu = V.tails(P)
                log(f"                               {N:2d}  {row(e)}  {int(ok)}  {tx:8.1e}  {tu:8.1e}")
                if ok and nmin is None:
                    nmin = N
            minimal[(kind, name)] = nmin
            log(f"    smallest passing N = {nmin} (layout.DEGREES: {LY.DEGREES[kind][name]})")
    return minimal


def region1_chain(kind, k, N):
    Tlo, Thi = 273.16, LY.T_TOP1
    t = np.linspace(Tlo, Thi, k + 1)
    patches, bands = [], []
    for i in range(k):
        a = Tlo if i == 0 else t[i] - 15.0
        b = Thi if i == k - 1 else t[i + 1] + 15.0
        P = LY.liquid_patch(kind, f"R1_{k}_{i}", a, b, source="1")
        LY.fit_patch(P, kind, N)
        patches.append(P)
        if i > 0:
            lo, hi = t[i] - 15.0, t[i] + 15.0
            bands.append((lo, hi) if kind == "B" else (LY.e_of_T_liquid(lo), LY.e_of_T_liquid(hi)))
    return Phase("liquid", kind, "z", patches, bands, cheb.weight_array(ORDER))


def region1_states(n, rng):
    fr, uu = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    q = n // 8
    fr[:q], fr[q:2 * q] = 0.0, 1.0
    uu[2 * q:3 * q], uu[3 * q:4 * q] = 0.0, 1.0
    T = 273.16 + uu * (LY.T_BL[0] - 273.16)
    pl = LY.p_lo_liquid(T)
    return V.ref_quantities(S.region_pT("1", pl + fr * (LY.P_HI - pl), T))


def patch_count_study(n, log):
    ref = region1_states(n, np.random.default_rng(3))
    for kind in ("A", "B"):
        log(f"[{kind}] region-1 liquid 273.16-605 K ({ref['rho'].size} states)   k   N  "
            + " ".join(f"{c:>9s}" for c in COLS) + "  meets  coefficients")
        for k in (1, 2, 4):
            for N in (8, 12, 16, 20, 24):
                ph = region1_chain(kind, k, N)
                e = V.errors(V.evaluate(ph, ref), ref, kind)
                log(f"                                              {k}  {N:2d}  {row(e)}  {int(V.meets(e))}"
                    f"      {k * (N + 1) ** 2}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "eos" / "convergence_report.txt"))
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    log("# tools/eos_fit/convergence.py report (generated; MIT)")
    log("# Errors: max over the state set; T [K], p_rel = |dp|/(rho c2), c2_rel, cv_rel relative, g_tol = |dg|/tol_g(T),")
    log("# d3 = T3 grad-c2 row (provisional 5e-2, not gated), psi = |ds| [J/(kg K)] (A) or |df| [J/kg] (B).")
    log("# meets = all T3 section 7 rows (T <= 1e-3, p_rel <= 1e-6, c2_rel <= 1e-4, cv_rel <= 1e-4, g_tol <= 1),")
    log("# every state in_table. tail_* = largest coefficient of the last four degrees / largest coefficient.")
    log("")
    log("## 1. Error against degree (T3 layout, one patch at a time)")
    minimal = degree_study(args.n, log)
    log("")
    log("## 2. Error against patch count (region-1 liquid, chains of k patches, 30 K bands)")
    patch_count_study(args.n, log)
    agree = all(minimal[(k, p)] == LY.DEGREES[k][p] for k in "AB" for p in LY.PATCHES)
    log("")
    log(f"smallest passing degrees agree with layout.DEGREES: {agree}")
    log(f"# runtime {time.time() - t0:.0f} s")
    pathlib.Path(args.out).write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
