"""Pytest-free self-check of the P0 prototype.  Exit status 0 iff every expected property holds.

usage: python selfcheck.py
"""
import math
import sys

import numpy as np

import stdg1d as S
from run_time_ode import series_exp_error_order

FAILS = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def order(problem, N, meshes, cfl, **kw):
    e = [S.run(problem, N, Ne, cfl, linear="sparse", **kw)["err"] for Ne in meshes]
    return math.log2(e[-2] / e[-1]), e


def main():
    rng = np.random.default_rng(0)
    # --- Chebyshev toolbox -------------------------------------------------
    for N in (1, 3, 6):
        o = S.ChebOps(N)
        f = rng.standard_normal((4, N + 1))
        check(f"N={N} DCT round trip", np.abs(o.to_nodal(o.to_modal(f)) - f).max() < 1e-13)
        check(f"N={N} spectral derivative exact on x^N", np.abs(o.diff(o.nodes**N) - N * o.nodes**(N - 1)).max() < 1e-12)
        v = rng.standard_normal(N + 1)  # random polynomial in P_N (nodal values)
        xg, wg = np.polynomial.legendre.leggauss(N + 2)
        prod = lambda l: np.sum(wg * o.eval_at(l, xg) * o.eval_at(v, xg))
        check(f"N={N} Legendre-test lifting: int v l+- = v(+-1)",
              abs(prod(o.lift_plus) - v[0]) < 1e-12 and abs(prod(o.lift_minus) - v[N]) < 1e-12)
    # --- time DG endpoint ----------------------------------------------------
    for N in range(1, 6):
        d = max(abs(S.time_dg_step(N, z) - S.pade(N, N + 1, z)) for z in (-1.3, -0.4, 0.5))
        check(f"N={N} slab end of y'=lambda y equals Pade({N},{N+1})", d < 1e-13, f"{d:.1e}")
        check(f"N={N} Pade({N},{N+1}) matches exp through z^{2*N+1} exactly", series_exp_error_order(N) == 2 * N + 1)
    for N in (1, 2, 3):
        e = []
        for m in (4, 8):
            y = 1.0
            for _ in range(m):
                y = S.time_dg_step(N, -2.0 / m, y)
            e.append(abs(y - math.exp(-2.0)))
        check(f"N={N} global slab-end order 2N+1={2*N+1}", math.log2(e[0] / e[1]) > 2 * N + 1 - 0.2, f"{math.log2(e[0]/e[1]):.2f}")
    # --- Jacobian by complex step vs finite differences ------------------------
    dg = S.SpaceTimeDG(2, 6, S.Burgers())
    q = rng.standard_normal(dg.ndof)
    qp = rng.standard_normal((6, 3))
    J = dg.jacobian_dense(q, qp, 0.07)
    Jfd = np.stack([(dg._res_flat(q + 1e-6 * e, qp, 0.07) - dg._res_flat(q - 1e-6 * e, qp, 0.07)) / 2e-6 for e in np.eye(dg.ndof)], axis=1)
    check("complex-step coloured Jacobian vs finite differences", np.abs(J - Jfd).max() < 1e-6, f"{np.abs(J-Jfd).max():.1e}")
    # --- padded (over-integrated) flux: Galerkin form == project-first with consistent traces --------
    for N in (2, 3):
        qp = rng.standard_normal((6, N + 1))
        Q = rng.standard_normal((6, N + 1, N + 1))
        M = (3 * N) // 2 + 1
        Rg = S.SpaceTimeDG(N, 6, S.Burgers(), pad=M, pad_mode="galerkin").residual(Q, qp, 0.3)
        Rp = S.SpaceTimeDG(N, 6, S.Burgers(), pad=M, pad_mode="project_first").residual(Q, qp, 0.3)
        R0 = S.SpaceTimeDG(N, 6, S.Burgers()).residual(Q, qp, 0.3)
        check(f"N={N} Galerkin (Pi_N last) == project-first with consistent traces", np.abs(Rg - Rp).max() < 1e-12)
        check(f"N={N} collocated residual differs from Galerkin (aliasing is real)", np.abs(Rg - R0).max() > 1e-3)
    # --- spatial orders ---------------------------------------------------------
    for problem, Ns, meshes in (("advection", (1, 2, 3), (16, 32)), ("burgers", (1, 2), (16, 32))):
        for N in Ns:
            o, e = order(problem, N, meshes, 0.5)
            check(f"{problem} N={N} CFL 0.5 order >= N+1-0.3", o > N + 1 - 0.3, f"order {o:.2f}")
    # --- conservation ------------------------------------------------------------
    for problem in ("advection", "burgers"):
        for pad in (None, 4):
            if pad and problem == "advection":
                continue
            r = S.run(problem, 3, 16, 2.0, pad=pad, linear="sparse")
            check(f"{problem} N=3 CFL 2 pad={pad} conservation", abs(r["mass_err"]) < 1e-12, f"{r['mass_err']:.1e}")
    r = S.run("burgers", 3, 16, 0.5, linear="sparse")
    check("burgers energy (int u^2/2) not increased before shock", r["energy_change"] < 1e-10, f"{r['energy_change']:.1e}")
    # --- Newton / GMRES ---------------------------------------------------------------
    for problem, cfl in (("advection", 2.0), ("burgers", 2.0)):
        rd = S.run(problem, 3, 16, cfl)
        rg = S.run(problem, 3, 16, cfl, linear="gmres")
        rb = S.run(problem, 3, 16, cfl, linear="gmres", precond="bj")
        check(f"{problem} GMRES/BJ solutions agree with dense LU",
              np.abs(rg["trace"] - rd["trace"]).max() < 1e-8 and np.abs(rb["trace"] - rd["trace"]).max() < 1e-8)
        gi, bi = np.mean(rg["stats"].gmres_its), np.mean(rb["stats"].gmres_its)
        check(f"{problem} block-Jacobi does not increase GMRES iterations", 0 < bi <= gi, f"{gi:.1f} -> {bi:.1f}")
        check(f"{problem} no Newton/GMRES failures", rd["stats"].failures == rg["stats"].failures == rb["stats"].failures == 0
              and min(rg["stats"].gmres_its + rb["stats"].gmres_its) > 0)
    rd, rs = S.run("burgers", 3, 16, 2.0), S.run("burgers", 3, 16, 2.0, linear="sparse")
    check("sparse LU of J equals dense LU of J", np.abs(rd["trace"] - rs["trace"]).max() < 1e-12)
    r = S.run("advection", 3, 16, 2.0)
    check("linear problem: one Newton step per slab", max(r["stats"].newton_its) == 1)
    print(f"\n{len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
