"""T7 checks, Section 7(b): preconditioners on linearized quasi-1D Euler slabs under KINSOL defaults (D16).

Reduced grid of t7_study.py (full tables: `python t7_study.py euler --full` and `python t7_study.py extra`;
the chapter quotes those). Asserted are structural statements only (no tuned thresholds):
  * LINE: one Krylov iteration at every Mach, CFL, N, flux;
  * TDL converges in every case of the reduced grid, with fewer iterations than BJ at CFL >= 16, and its count
    at Mach 1e-3 does not exceed its count at Mach 0.5 by more than a factor 2 (Mach independence);
  * BJ degrades with CFL (count at CFL 256 > 5x count at CFL 1, or failure);
  * Rusanov dissipation makes BJ worse than the upwind ('roe') flux at Mach 1e-3, CFL 16.
"""
from t1_common import check, finish
import t7_study

out = {}
t7_study.euler(False, out)
check("LINE: 1 Krylov iteration in every case", all(v["LINE"] == 1 for v in out.values()))
check("TDL converges in every case", all(v["TDL"] is not None for v in out.values()))
big = 10 ** 9
for flux in ("roe", "rusanov"):
    for N in (2, 4):
        g = lambda mach, cfl, nm: out[("euler", mach, flux, N, cfl, 0.25)][nm]
        bj = lambda mach, cfl: g(mach, cfl, "BJ") or big
        ok = all(g(m, c, "TDL") < bj(m, c) for m in (1e-3, 0.5) for c in (16, 256))
        ok = ok and all(bj(m, 256) > 5 * bj(m, 1) for m in (1e-3, 0.5))
        ok = ok and all(g(1e-3, c, "TDL") <= 2 * g(0.5, c, "TDL") for c in (1, 16, 256))
        check(f"{flux}, N={N}: TDL {[g(m, c, 'TDL') for m in (1e-3, 0.5) for c in (1, 16, 256)]} vs "
              f"BJ {[g(m, c, 'BJ') for m in (1e-3, 0.5) for c in (1, 16, 256)]}", ok)
for N in (2, 4):
    a = out[("euler", 1e-3, "rusanov", N, 16, 0.25)]["BJ"] or big
    b = out[("euler", 1e-3, "roe", N, 16, 0.25)]["BJ"]
    check(f"Mach 1e-3, CFL 16, N={N}: BJ with Rusanov ({a}) worse than with upwind ({b})", a > b)
finish()
