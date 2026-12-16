"""T7 checks, Section 8.2: stiff relaxation sources (model of D5 for L3/L4).

Two ideal-gas Euler 'phases' (m = 6) with linear velocity/energy exchange of rate kappa (t7_common.Relaxed2):
the source Jacobian -kappa C does not commute with the (block-diagonal) flux Jacobian, so the characteristic
Kronecker form (KFD) cannot contain it, whereas the tau-diagonalized forms (TDJ, TDL) and the exact blocks do.

Measured: total Krylov iterations under the KINSOL-default emulation (t7_common.kinsol_linear), N = 3, K = 16,
acoustic CFL 1 and 64, kappa * dt from 0 to 1e6.  '-': not converged within the reporting cap (1000) / mxiter.
  Rem 8.2 (numerical)  KFD (source dropped) fails once kappa dt >> 1; TDJ ~ BJ; TDL and LINE are independent
                       of kappa dt.  With the source frozen in tau (it is linear here) TDL's only error is the
                       tau-variation of the flux Jacobian.
"""
import numpy as np
from t1_common import check, finish
from t7_common import Relaxed2, Slab, project_state, study, cell

N, K = 3, 16
names = ("BJ", "KFD", "TDJ", "pMGx0", "TDL", "LINE")


def state(sp):
    def fun(x, t):
        ph = 2 * np.pi * (x - sp * t)
        out = []
        for (M, a) in ((0.05, 0.0), (0.2, 1.0)):
            rho = (1.0 + 4 * a) * (1 + 0.1 * np.sin(ph + a))          # 'phase 2' is five times denser
            u = M * (1 + 0.1 * np.cos(ph))
            p = (1 + 0.02 * np.sin(2 * ph)) / 1.4
            out += [rho, rho * u, p / 0.4 + 0.5 * rho * u * u]
        return np.array(out)
    return fun


res = {}
print(f"   cells = {'/'.join(names)}")
for cfl in (1.0, 64.0):
    for kdt in (0.0, 1.0, 1e2, 1e4, 1e6):
        dt = cfl / K / 1.3
        ph = Relaxed2(kdt / dt)
        U = project_state(state(0.25 / dt), ph, N, K, dt)
        sl = Slab(ph, N, K, dt, U, M=2 * N + 1, flux="rusanov")
        sl.jacobian()
        r = study(sl, names, budget=1000)
        res[(cfl, kdt)] = r
        print(f"   CFL {cfl:4g}  kappa*dt {kdt:8.0e} | " + "/".join(cell(r, n) for n in names), flush=True)

tdl = [res[k]["TDL"] for k in res]
check(f"LINE: one Krylov iteration for every kappa*dt and CFL", all(res[k]["LINE"] == 1 for k in res))
check(f"TDL converges for every kappa*dt and CFL (totals {min(tdl)}..{max(tdl)})", all(v is not None for v in tdl))
check("KFD (no source) is worse than BJ at kappa*dt = 1e6 (or fails)",
      all(res[(c, 1e6)]["KFD"] is None or res[(c, 1e6)]["KFD"] > 3 * res[(c, 1e6)]["BJ"] for c in (1.0,)))
check("TDJ stays within a factor 2 of BJ at CFL 1 for all kappa*dt",
      all(res[(1.0, k)]["TDJ"] is not None and res[(1.0, k)]["TDJ"] <= 2 * res[(1.0, k)]["BJ"]
          for k in (0.0, 1.0, 1e2, 1e4, 1e6)))
finish()
