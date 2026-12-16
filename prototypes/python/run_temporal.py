"""Temporal-refinement study for the PDE: fixed spatial mesh, vary the number of slabs.

Error = max-norm difference of the final trace to a reference run on the same mesh with 64 slabs
(isolates the time error).  Compares CGL-collocated and padded (Galerkin) nonlinearity for Burgers
and the linear advection problem.   usage: python run_temporal.py
"""
import numpy as np

import stdg1d as S


def study(problem, N, Ne, pad):
    ref = S.run(problem, N, Ne, 1.0, linear="sparse", pad=pad, nsteps=64)["trace"]
    errs = [np.max(np.abs(S.run(problem, N, Ne, 1.0, linear="sparse", pad=pad, nsteps=m)["trace"] - ref)) for m in (2, 4, 8, 16)]
    o = [np.log2(errs[i] / errs[i + 1]) for i in range(3)]
    return errs, o


if __name__ == "__main__":
    print("| problem | N | Ne | nonlinearity | max-norm diff to 64-slab reference at 2,4,8,16 slabs | observed orders |")
    print("|---|---|---|---|---|---|")
    for problem, Ns in (("advection", (1, 2, 3)), ("burgers", (1, 2, 3, 4))):
        for N in Ns:
            for pad in ((None,) if problem == "advection" else (None, (3 * N) // 2 + 1)):
                errs, o = study(problem, N, 32, pad)
                lab = "linear" if problem == "advection" else ("CGL collocation" if pad is None else f"padded M={pad}")
                print(f"| {problem} | {N} | 32 | {lab} | " + ", ".join(f"{e:.1e}" for e in errs) + " | " + ", ".join(f"{x:.2f}" for x in o) + " |")
