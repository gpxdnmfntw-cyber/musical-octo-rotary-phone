"""Newton / GMRES iteration counts: dense LU vs GMRES vs GMRES + element-block Jacobi.

usage: python run_solver_stats.py [--workers 4]   (markdown on stdout)
GMRES: relative tolerance 1e-10 on the (left-preconditioned) residual, restart 60, <= 40 restarts;
'n.c.' marks a linear solve that did not converge within that budget.
"""
import argparse
import math
from multiprocessing import Pool

import numpy as np

import stdg1d as S


def job(a):
    problem, N, Ne, cfl = a
    out = dict(problem=problem, N=N, Ne=Ne, cfl=cfl)
    base = None
    for label, kw in (("dense", dict(linear="dense")), ("gmres", dict(linear="gmres")),
                      ("bj", dict(linear="gmres", precond="bj"))):
        r = S.run(problem, N, Ne, cfl, **kw)
        st = r["stats"]
        g = st.gmres_its
        out[label] = dict(newton=float(np.mean(st.newton_its)), nsteps=r["nsteps"], fail=st.failures,
                          gmres_mean=float(np.mean(np.abs(g))) if g else 0.0, gmres_max=int(np.max(np.abs(g))) if g else 0,
                          nc=int(sum(1 for x in g if x < 0)))
        tr = r["trace"]
        if base is None:
            base = tr
            out["err"] = r["err"]
        else:
            out[label]["diff"] = float(np.max(np.abs(tr - base)))
    return out


def fmt(d):
    g = f"{d['gmres_mean']:.1f} / {d['gmres_max']}" + (f" (n.c. x{d['nc']})" if d["nc"] else "")
    return g


def markdown(res):
    L = ["| problem | N | Ne | CFL | slabs | Newton its/slab | GMRES its/Newton step (mean / max), no precond | with block-Jacobi | max abs diff vs dense (none / BJ) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['problem']} | {r['N']} | {r['Ne']} | {r['cfl']:g} | {r['dense']['nsteps']} | {r['dense']['newton']:.2f} | "
                 f"{fmt(r['gmres'])} | {fmt(r['bj'])} | {r['gmres']['diff']:.1e} / {r['bj']['diff']:.1e} |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    J = []
    for problem in ("advection", "burgers"):
        for cfl in (0.5, 2.0, 10.0):
            for N in (1, 2, 3, 4, 5, 6):
                J.append((problem, N, 16, cfl))
    for problem in ("advection", "burgers"):  # mesh dependence at N = 3
        for cfl in (0.5, 10.0):
            for Ne in (8, 32, 64):
                J.append((problem, 3, Ne, cfl))
    with Pool(a.workers) as p:
        res = p.map(job, J, chunksize=1)
    order = {j: i for i, j in enumerate(J)}
    res.sort(key=lambda r: order[(r["problem"], r["N"], r["Ne"], r["cfl"])])
    print(markdown(res))
