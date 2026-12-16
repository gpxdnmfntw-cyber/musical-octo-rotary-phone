"""T7 checks, Section 9.1 (review item B1): a priori choice between TDL and the exact line solve (LINE).

Rule (exact, threshold-free; no Krylov-count or residual threshold, no KINSOL failure flag):
  an element passes if no characteristic speed (u - c, u, u + c for Euler) changes sign across its tau-nodes at
  any of its spatial nodes, evaluated from the current iterate on the tensor CGL grid where the Jacobian blocks
  G(tau_k) are evaluated (padded, M = 2N + 1); a pipe line uses TDL iff all its elements pass, else LINE
  (t7_common.tdl_element_ok, AutoLine).

Measured: total Krylov iterations under the KINSOL-default emulation (t7_common.kinsol_linear_status), K = 32,
upwind ('roe') fluctuations unless stated. A failed run shows the emulated KINSOL return ('NR' =
KIN_LINSOLV_NO_RECOVERY, 'MXIT' = KIN_MAXITER_REACHED) or 'cap' (reporting cap of the study, not a KINSOL
return). Krylov iterations per Newton step are printed as a diagnostic only (reported, never acted on: D16).

Asserted (structural only):
  * the predicate passes for every element whenever the state is constant in tau (phi = 0), and for every
    case of the Rem 4.7 sweep with Mach != 1 (no sonic point in the base state);
  * at Mach 1 with phi > 0 some elements fail, so the line uses LINE and takes one Krylov iteration
    (in particular at CFL 64 and 256, for N = 2, 4, 8 and both fluxes);
  * where the predicate passes, the selected preconditioner is TDL and its count equals TDL's.
"""
import numpy as np
from t1_common import check, finish
from t7_common import make_slab, study, cell, tdl_element_ok

K = 32
BUDGET = 1000

print("-- predicate and selected level, Euler roe, N = 4: cells = failing elements / level / AUTO / TDL / LINE")
res = {}
for mach in (0.8, 1.0, 1.3, 2.0):
    for phi in (0.0, 0.02, 0.05, 0.25):
        cells = []
        for cfl in (4, 16, 64, 256):
            sl = make_slab("euler", 4, K, cfl, mach, flux="roe", M=9, phi=phi)
            r = study(sl, ("AUTO", "TDL", "LINE"), budget=BUDGET)
            res[(mach, phi, cfl)] = r
            cells.append(f"{r['AUTO/failing_elements']:2d}/{r['AUTO/level']:>4}/{cell(r, 'AUTO')}/"
                         f"{cell(r, 'TDL')}/{cell(r, 'LINE')}")
        print(f"   M={mach:g} phi={phi:g} | " + " | ".join(cells), flush=True)

check("phi = 0: every element passes (coefficients constant in tau), level TDL",
      all(res[(m, 0.0, c)]["AUTO/failing_elements"] == 0 and res[(m, 0.0, c)]["AUTO/level"] == "TDL"
          for m in (0.8, 1.0, 1.3, 2.0) for c in (4, 16, 64, 256)))
check("Mach 0.8, 1.3, 2.0: every element passes for every phi and CFL",
      all(res[(m, p, c)]["AUTO/failing_elements"] == 0
          for m in (0.8, 1.3, 2.0) for p in (0.0, 0.02, 0.05, 0.25) for c in (4, 16, 64, 256)))
check("Mach 1, phi > 0: some element fails, level LINE, 1 Krylov iteration at every CFL",
      all(res[(1.0, p, c)]["AUTO/failing_elements"] > 0 and res[(1.0, p, c)]["AUTO/level"] == "LINE"
          and res[(1.0, p, c)]["AUTO"] == 1 for p in (0.02, 0.05, 0.25) for c in (4, 16, 64, 256)))
check("where the predicate passes, AUTO is TDL (same count)",
      all(r["AUTO"] == r["TDL"] for r in res.values() if r["AUTO/level"] == "TDL"))

print("\n-- silent degradation of TDL without the predicate (diagnostic only): Mach 1, phi = 0.25, N = 4")
for cfl in (16, 64, 256):
    r = res[(1.0, 0.25, cfl)]
    per = r["TDL/per_newton"]
    print(f"   CFL {cfl:4g}: TDL {cell(r, 'TDL')} in {r['TDL/newton']} Newton steps, Krylov per step {per}; "
          f"selected LINE: {cell(r, 'AUTO')}", flush=True)

print("\n-- Mach 1, phi = 0.25, CFL 64 and 256 (the B1 cases): cells = failing elements / level / AUTO / TDL")
b1 = {}
for flux in ("roe", "rusanov"):
    for N in (2, 4, 8):
        cells = []
        for cfl in (64, 256):
            sl = make_slab("euler", N, K, cfl, 1.0, flux=flux, M=2 * N + 1, phi=0.25)
            names = ("AUTO", "TDL") if N < 8 else ("AUTO",)
            r = study(sl, names, budget=BUDGET)
            b1[(flux, N, cfl)] = r
            cells.append(f"{r['AUTO/failing_elements']:2d}/{r['AUTO/level']:>4}/{cell(r, 'AUTO')}/"
                         + (cell(r, "TDL") if "TDL" in names else "  n/r"))
        print(f"   {flux:7s} N={N} | " + " | ".join(cells), flush=True)
check("Mach 1, CFL 64 and 256, N = 2, 4, 8, both fluxes: predicate selects LINE, 1 Krylov iteration",
      all(r["AUTO/level"] == "LINE" and r["AUTO"] == 1 for r in b1.values()))

print("\n-- cases of the Section 7.2/7.3 tables with Mach <= 0.5 (phi = 0.25): failing elements")
lowm = []
for flux in ("roe", "rusanov"):
    for mach in (1e-3, 1e-2, 0.1, 0.5):
        for N in (2, 4, 8):
            for cfl in (0.1, 16, 256):
                sl = make_slab("euler", N, K, cfl, mach, flux=flux, M=2 * N + 1, phi=0.25)
                lowm.append(int((~tdl_element_ok(sl)).sum()))
print(f"   {len(lowm)} slabs, failing elements: max {max(lowm)}")
check("Mach <= 0.5: every element passes in every case of the Section 7 tables (TDL rows unchanged)",
      max(lowm) == 0)

print("\n-- node set (diagnostic): padded grid M = 2N+1 vs the N+1 CGL nodes, and face mean states, N = 4")
same = True
for mach, phi in ((1.0, 0.02), (1.0, 0.05), (1.0, 0.25), (0.8, 0.25), (1.3, 0.25)):
    sl = make_slab("euler", 4, K, 64, mach, flux="roe", M=9, phi=phi)
    pad = ~tdl_element_ok(sl)
    sl1 = make_slab("euler", 4, K, 64, mach, flux="roe", M=4, phi=phi)
    nopad = ~tdl_element_ok(sl1)
    left, right = sl.face_states(sl.U)                                     # (K+1, m, M1) at padded tau-nodes
    mean = np.moveaxis(0.5 * (left + right), 1, 0)
    rho, u, p = sl.ph.prim(mean)
    c = np.sqrt(sl.ph.g * p / rho)
    lam = np.array([u - c, u, u + c])                                      # (field, face, tau)
    face = ((lam.max(axis=2) > 0) & (lam.min(axis=2) < 0)).any(axis=0)     # (K+1,)
    face_el = face[:-1] | face[1:]
    extra = int((face_el & ~pad).sum())
    print(f"   M={mach:g} phi={phi:g}: failing elements padded {pad.sum()}, unpadded {nopad.sum()}, "
          f"elements added by face mean states {extra}; line level padded/unpadded: "
          f"{'LINE' if pad.any() else 'TDL'}/{'LINE' if nopad.any() else 'TDL'}")
    same = same and (pad.any() == nopad.any()) and (pad.any() or not face_el.any())
check("line level is the same for padded and unpadded node sets and with face mean states", same)
finish()
