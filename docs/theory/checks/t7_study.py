"""T7 numerical study (Section 7 of the chapter): preconditioner comparison under KINSOL defaults (D16).

Measure: total Krylov iterations of the KINSOL-default inexact Newton iteration (Eisenstat-Walker choice 1,
fnormtol = uround^(1/3), SPGMR with the stdg defaults maxl = 30 / 5 restarts; t7_common.kinsol_linear_status) on the
exactly linearized slab F0 + J x = 0, K = 32 elements, padded M = 2N+1, random F0 with ||F0||_inf = 1.
A failed run shows the (emulated) KINSOL return instead of a count: 'NR' = KIN_LINSOLV_NO_RECOVERY (SPGMR could
not reduce the linear residual at all), 'MXIT' = KIN_MAXITER_REACHED (mxiter = 200); 'cap' = the reporting cap
on Krylov iterations ('budget', a cap of this study only, not a KINSOL return) was exceeded while every linear
solve still reduced the residual.

Preconditioners:  BJ     exact element blocks (block-Jacobi)
                  KFD    Kronecker / fast-diagonalization element blocks (frozen Abar, characteristic fields)
                  TDJ    element blocks with coefficients frozen in tau (L_tau (x) I + I (x) Gbar)
                  pMGx0  two-level p-multigrid, coarse space P_N(tau) (x) P_0(xi) (line solve), BJ smoother
                  pMG1   two-level p-multigrid, coarse space P_1(tau) (x) P_1(xi) (line solve), BJ smoother
                  TDL    stage-diagonalized line solve (coefficients frozen in tau, N+1 complex block-
                         tridiagonal systems with blocks m(N+1))
                  LINE   exact block-tridiagonal line solve (blocks m(N+1)^2)

Usage:  python t7_study.py {scalar|euler|extra} [--full]
"""
import sys
import time
import numpy as np
from t7_common import make_slab, study, fmt, cell, kinsol_linear_status, build_prec

K = 32
CFLS = (0.1, 1, 4, 16, 64, 256)
BUDGET = 1000


def run(kind, N, cfl, mach, flux, names, phi=0.25, K_=K, **kw):
    sl = make_slab(kind, N, K_, cfl, mach, flux=flux, M=2 * N + 1, phi=phi)
    return study(sl, names, budget=BUDGET, **kw)


def table(kind, mach, flux, Ns, names, phi=0.25, cfls=CFLS, out=None):
    print(f"\n-- {kind}" + (f", Mach {mach:g}" if mach else "") + f", flux {flux}, phi = {phi}: "
          f"cells = " + "/".join(names))
    print("   N | " + " | ".join(f"CFL {c:g}".center(6 * len(names) - 1) for c in cfls))
    for N in Ns:
        cells = []
        for cfl in cfls:
            r = run(kind, N, cfl, mach, flux, names, phi)
            if out is not None:
                out[(kind, mach, flux, N, cfl, phi)] = r
            cells.append("/".join(cell(r, n) for n in names))
        print(f"  {N:2d} | " + " | ".join(cells), flush=True)


def scalar(full, out=None):
    Ns = range(1, 9) if full else (2, 4)
    cfls = CFLS if full else (1, 16, 256)
    table("advection", None, "roe", Ns, ("BJ", "pMGx0", "pMG1", "TDL", "LINE"), cfls=cfls, out=out)
    table("burgers", None, "rusanov", Ns, ("BJ", "KFD", "TDJ", "pMGx0", "pMG1", "TDL", "LINE"), cfls=cfls, out=out)
    if full:
        table("burgers", None, "rusanov", (2, 4, 8), ("TDJ", "TDL"), phi=0.0, out=out)
        table("burgers", None, "rusanov", (2, 4, 8), ("TDJ", "TDL"), phi=0.05, out=out)


def euler(full, out=None):
    Ns = range(1, 9) if full else (2, 4)
    machs = (1e-3, 1e-2, 0.1, 0.5, 1.0) if full else (1e-3, 0.5)
    cfls = CFLS if full else (1, 16, 256)
    for flux in ("roe", "rusanov"):
        for mach in machs:
            table("euler", mach, flux, Ns, ("BJ", "pMGx0", "TDL", "LINE"), cfls=cfls, out=out)
    if full:
        for mach in (1e-3, 0.5):
            table("euler", mach, "roe", (2, 4), ("BJ", "KFD", "TDJ"), out=out)


def extra():
    print("\n-- TDL vs unsteadiness phi (wavelengths travelled by the base state per slab) and amplitude eps;")
    print("   Euler, roe, Mach 0.1, CFL 64: total Krylov (Newton steps)")
    for eps in (0.1, 0.3):
        for N in (2, 4, 8):
            cells = []
            for phi in (0.0, 0.05, 0.25, 0.5, 1.0):
                sl = make_slab("euler", N, K, 64, 0.1, flux="roe", M=2 * N + 1, phi=phi, eps=eps)
                r = study(sl, ("TDL",))
                cells.append(f"phi={phi:g}: {cell(r, 'TDL')} ({r['TDL/newton']})")
            print(f"   eps={eps} N={N} | " + " | ".join(cells), flush=True)
    print("\n-- mesh dependence, Euler roe, Mach 0.01, CFL 64, N = 4: BJ/pMGx0/TDL/LINE")
    for K_ in (8, 16, 32, 64, 128):
        r = run("euler", 4, 64, 0.01, "roe", ("BJ", "pMGx0", "TDL", "LINE"), K_=K_)
        print(f"   K={K_:4d} | " + "/".join(cell(r, n) for n in ("BJ", "pMGx0", "TDL", "LINE")), flush=True)
    print("\n-- SUNDIALS-native SPGMR defaults (maxl = 5, no restarts) instead of the stdg defaults (30 / 5);")
    print("   Euler roe, N = 4: BJ/pMGx0/TDL/LINE")
    for mach in (1e-3, 0.5):
        cells = []
        for cfl in CFLS:
            r = run("euler", 4, cfl, mach, "roe", ("BJ", "pMGx0", "TDL", "LINE"), restart=5, max_restarts=0)
            cells.append("/".join(cell(r, n) for n in ("BJ", "pMGx0", "TDL", "LINE")))
        print(f"   M={mach:g} | " + " | ".join(cells), flush=True)
    print("\n-- sign change of a characteristic speed in time (moving sonic point); Euler roe, N = 4:")
    print("   cells = pMGx0(BJ smoother)/pMGx0(TDJ smoother)/TDL/LINE for CFL 4 | 16 | 64 | 256")
    from t7_common import PMG, prec_block_jacobi, td_element_blocks
    for mach in (0.8, 1.0, 1.3, 2.0):
        for phi in (0.0, 0.02, 0.05, 0.25):
            cells = []
            for cfl in (4, 16, 64, 256):
                sl = make_slab("euler", 4, K, cfl, mach, flux="roe", M=9, phi=phi)
                r = study(sl, ("pMGx0", "TDL", "LINE"), budget=BUDGET)
                F0 = np.random.default_rng(3).standard_normal(sl.K * sl.b)
                P = PMG(sl, 0, prec_block_jacobi(sl, td_element_blocks(sl)), False)
                its, nwt, st, _ = kinsol_linear_status(sl.matvec, F0, P, budget=BUDGET)
                cells.append("/".join([cell(r, "pMGx0"), fmt(its if st == "ok" else None, st), cell(r, "TDL"),
                                       cell(r, "LINE")]))
            print(f"   M={mach:g} phi={phi:g} | " + " | ".join(cells), flush=True)
    print("\n-- p-multigrid variants, Euler roe, Mach 0.01, N = 4 (smoother/coarse space/restriction/cycle)")
    for cfl in (1, 16, 256):
        sl = make_slab("euler", 4, K, cfl, 0.01, flux="roe", M=9, phi=0.25)
        F0 = np.random.default_rng(3).standard_normal(sl.K * sl.b)
        bj, tdj = prec_block_jacobi(sl), prec_block_jacobi(sl, td_element_blocks(sl))
        variants = (("BJ, xi->0, Galerkin, V01", PMG(sl, 0, bj, False)),
                    ("BJ, xi->0, Galerkin, V11", PMG(sl, 0, bj, False, cycle="V11")),
                    ("BJ, xi->0, truncation, V01", PMG(sl, 0, bj, False, restriction="truncation")),
                    ("BJ, xi->1, Galerkin, V01", PMG(sl, 1, bj, False)),
                    ("TDJ, xi->0, Galerkin, V01", PMG(sl, 0, tdj, False)),
                    ("BJ, xi,tau->0, Galerkin, V01", PMG(sl, 0, bj, True)),
                    ("BJ, xi,tau->1, Galerkin, V01", PMG(sl, 1, bj, True)),
                    ("BJ, xi,tau->2, Galerkin, V01", PMG(sl, 2, bj, True)))
        for nm, P in variants:
            its, nwt, st, _ = kinsol_linear_status(sl.matvec, F0, P, budget=BUDGET)
            print(f"   CFL {cfl:4g} | {nm:30s} | {its if st == 'ok' else st:>5} ({nwt})", flush=True)


if __name__ == "__main__":
    t = time.time()
    what = sys.argv[1] if len(sys.argv) > 1 else "scalar"
    full = "--full" in sys.argv
    {"scalar": lambda: scalar(full), "euler": lambda: euler(full), "extra": extra}[what]()
    print(f"\n[{time.time() - t:.0f} s]")
