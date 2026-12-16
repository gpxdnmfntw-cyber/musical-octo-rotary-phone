"""T7 checks, Section 7(a): preconditioners on scalar advection / Burgers slabs under KINSOL defaults (D16).

Reduced grid of t7_study.py (full tables: `python t7_study.py scalar --full`; the chapter quotes those).
Asserted are structural statements only (no tuned thresholds):
  * LINE (exact line solve): one Krylov iteration, at every CFL and N;
  * TDL: one Krylov iteration for advection (coefficients constant in tau: exact, Prop 4.5);
  * constant coefficients: KFD and TDJ element blocks equal the exact blocks (same counts as BJ, Prop 4.1);
  * BJ total grows from CFL 1 to CFL 256; TDL (Burgers) needs fewer iterations than BJ at CFL >= 16;
  * pMG with tau-coarsening (pMG1) needs more iterations than pMGx0 at CFL 256 (Prop 5.3).
"""
import numpy as np
from t1_common import check, finish
from t7_common import make_slab, kfd_element_blocks, td_element_blocks
import t7_study

out = {}
t7_study.scalar(False, out)
adv = {k: v for k, v in out.items() if k[0] == "advection"}
bur = {k: v for k, v in out.items() if k[0] == "burgers"}
check("LINE: 1 Krylov iteration in every case", all(v["LINE"] == 1 for v in out.values()))
check("advection: TDL is exact (1 Krylov iteration)", all(v["TDL"] == 1 for v in adv.values()))
for N in (2, 5):
    sl = make_slab("advection", N, 6, 8.0, flux="roe", M=2 * N + 1)
    d = max(np.abs(kfd_element_blocks(sl) - sl.Bd).max(), np.abs(td_element_blocks(sl) - sl.Bd).max())
    check(f"advection N={N}: KFD and TDJ blocks == exact blocks ({d:.1e})", d < 1e-11)
for N in (2, 4):
    b = {c: bur[("burgers", None, "rusanov", N, c, 0.25)] for c in (1, 16, 256)}
    check(f"Burgers N={N}: BJ {b[1]['BJ']} -> {b[256]['BJ']} (CFL 1 -> 256) grows; TDL {b[16]['TDL']}, {b[256]['TDL']} "
          f"< BJ at CFL 16, 256; pMG1 {b[256]['pMG1']} > pMGx0 {b[256]['pMGx0']} at CFL 256",
          b[256]["BJ"] > 5 * b[1]["BJ"] and b[16]["TDL"] < b[16]["BJ"] and b[256]["TDL"] < b[256]["BJ"]
          and b[256]["pMG1"] > b[256]["pMGx0"])
finish()
