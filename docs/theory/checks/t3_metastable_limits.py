"""T3 check: what the IF97 equations do beyond saturation (section 2 of T3).

Measured facts (all numbers are properties of the *equations*, not of water):

 1. Region 1 (Gibbs polynomial) continued below p_sat: kappa_T > 0 everywhere,
    i.e. there is NO mechanical spinodal; the continuation ends at the fold
    c_v -> 0+ of the map (p,T) -> (rho,e), where c^2 -> +infinity (P2.1).
 2. Comparison with the superheated-liquid continuation of IAPWS-95 (which has
    a liquid spinodal): region 1 follows it closely over most of the way and
    stays stiff where IAPWS-95 loses stability.
 3. Region 2 basic equation (eq. 15) vs metastable-vapour equation (eq. 18):
    fold positions, the 5 % equilibrium-moisture line, and the mismatch of the
    two equations on the saturation line.
 4. Region 3 (Helmholtz): van der Waals loop with two mechanical spinodals,
    c^2 > 0 across the whole loop, Maxwell construction vs region 4.
 5. Maxwell construction g_1 = g_2 vs the region-4 saturation equation: the
    internal consistency of IF97 that sets the target for the surrogates.
"""
import numpy as np
from scipy.optimize import brentq
from iapws import iapws95 as _m95

import t3_common as tc

chk = tc.Check("t3_metastable_limits")

_W = _m95.IAPWS95()


def p95(rho, T):
    """IAPWS-95 pressure [Pa] from the Helmholtz equation, no phase logic."""
    return float(_W._Helmholtz(float(rho), float(T))["P"]) * 1e3


h95 = _W._Helmholtz(996.556, 300.0)
chk.ok(abs(p95(996.556, 300.0) / 0.992418352e5 - 1) < 1e-8
       and abs(float(h95["cv"]) / 4.13018112 - 1) < 1e-8,
       "IAPWS-95 evaluator reproduces the release check value at 300 K, 996.556 kg/m3 "
       "(p = 0.0992418352 MPa, c_v = 4.13018112 kJ/(kg K))")


def first_nonpos(x, y):
    i = np.where(~(y > 0))[0]
    return None if len(i) == 0 else int(i[0])


# ---------------------------------------------------------------------------
# 1. region 1 continued to low / negative pressure
# ---------------------------------------------------------------------------
print("  Region 1 isotherms continued from p_sat down to -1000 MPa:")
print("      T [K]   p_sat [MPa]   fold c_v=0 at p [MPa]   rho_fold   min c [m/s]   max c before fold")
ok_kT = True
ok_blow = True
fold = {}
TS1 = (273.15, 300.0, 350.0, 400.0, 450.0, 500.0, 550.0, 575.0, 600.0, 610.0, 620.0, 623.15)
for T in TS1:
    ps = float(tc.psat(T))
    p = np.linspace(ps, -1000e6, 800001)
    st = tc.region1(p, T)
    i = first_nonpos(p, st["cv"])
    ok_kT &= bool(np.all(st["kT"][:i] > 0)) and bool(np.all(st["v"][:i] > 0))
    j = first_nonpos(p, st["kT"])
    ok_kT &= (j is None) or (i is not None and j > i)
    c = np.sqrt(st["c2"][:i])
    ok_blow &= i is not None and c.max() > 1e4
    fold[T] = p[i]
    print(f"      {T:7.2f}  {ps / 1e6:9.4f}     {p[i] / 1e6:10.2f}            {st['rho'][i]:7.1f}"
          f"    {c.min():7.1f}       {c.max():9.0f}")
chk.ok(ok_kT, "region 1: kappa_T > 0 and v > 0 on every continued isotherm up to its fold "
              "-> no mechanical spinodal (P2.1)")
chk.ok(ok_blow, "region 1: the continuation ends at c_v -> 0+ with c -> infinity "
                "(c > 10^4 m/s before every fold)")
chk.ok(fold[600.0] < 0 < fold[620.0] and fold[300.0] < -300e6,
       "region 1 fold: below -300 MPa at 300 K, crosses p = 0 between 600 K and 620 K "
       f"({fold[620.0] / 1e6:+.2f} MPa at 620 K, {fold[623.15] / 1e6:+.2f} MPa at 623.15 K)")

# ---------------------------------------------------------------------------
# 2. region 1 vs IAPWS-95 in the superheated liquid
# ---------------------------------------------------------------------------
print("  Region 1 vs IAPWS-95 along isotherms (depth = fraction of p_sat - p_spinodal,95):")
print("      T [K]   p_sp95 [MPa]  rho_sp95 |  p_IF97 - p_95(rho_IF97, T) [MPa] at depth 25/50/75/100 % "
      "| (dp/drho)_T IF97 at 100 % [m2/s2]")
ok_dev = True
ok_stiff = True
sp95 = {}
for T in (300.0, 400.0, 500.0, 550.0, 575.0, 600.0, 620.0):
    ps = float(tc.psat(T))
    rho0 = float(tc.region1(ps, T)["rho"])
    rs = np.linspace(rho0, 0.6 * rho0, 1601)
    pv = np.array([p95(r, T) for r in rs])
    i = int(np.where(np.diff(pv) > 0)[0][0])
    # refine the minimum of p_95(rho) on the bracketing interval
    rr = np.linspace(rs[i + 1], rs[i - 1], 201)
    pr = np.array([p95(r, T) for r in rr])
    k = int(np.argmin(pr))
    psp, rsp = pr[k], rr[k]
    sp95[T] = psp
    dev = []
    for fr in (0.25, 0.5, 0.75, 1.0):
        st = tc.region1(ps + fr * (psp - ps), T)
        dev.append((float(st["p"]) - p95(st["rho"], T)) / 1e6)
    stiff = float(tc.region1(psp, T)["dpdrho_T"])
    if T >= 400.0:
        ok_dev &= abs(dev[0]) < 0.06 and abs(dev[1]) < 0.15
    ok_stiff &= stiff > 3e4
    print(f"      {T:6.1f}   {psp / 1e6:9.2f}    {rsp:7.1f}  |  " + "  ".join(f"{d:+8.3f}" for d in dev)
          + f"  |  {stiff:9.3e}")
chk.ok(ok_dev, "region 1 follows IAPWS-95 in the superheated liquid: |dp| < 0.06 MPa at 25 % and "
               "< 0.15 MPa at 50 % of the way to the IAPWS-95 spinodal (T >= 400 K)")
chk.ok(ok_stiff, "at the IAPWS-95 liquid spinodal ((dp/drho)_T = 0 there) region 1 still has "
                 "(dp/drho)_T > 3e4 m2/s2: it cannot represent the loss of stability")
chk.ok(all(fold[T] < sp95[T] for T in sp95),
       "the region-1 fold lies beyond (at lower pressure than) the IAPWS-95 liquid spinodal at every T")

# ---------------------------------------------------------------------------
# 3. vapour side: eq. 15 vs eq. 18
# ---------------------------------------------------------------------------
print("  Vapour isotherms continued above p_sat (S = p/p_sat): first c_v <= 0 or kappa_T <= 0")
print("      T [K]    S_fold(eq.15)   S_fold(eq.18)")
S = np.linspace(1.0, 80.0, 400001)
sf = {}
for T in (300.0, 350.0, 400.0, 450.0, 500.0, 550.0, 584.15, 600.0, 623.15):
    ps = float(tc.psat(T))
    row = []
    for reg in ("2", "2m"):
        st = tc.state_pT(reg, S * ps, T)
        i = first_nonpos(S, np.minimum(st["cv"], st["kT"]))
        row.append(None if i is None else S[i])
    sf[T] = row
    print(f"      {T:7.2f}   {row[0]:8.3f}        " + ("   > 80" if row[1] is None else f"{row[1]:8.3f}"))
chk.ok(all(r[0] is not None and (r[1] is None or r[1] > r[0]) for r in sf.values()),
       "eq. 15 folds at a finite supersaturation on every isotherm; eq. 18 reaches further")

print("  5 % equilibrium-moisture line (stated limit of eq. 18):")
print("      p [MPa]   T_sat [K]  T_5% [K]  subcooling [K]  S=p/p_sat(T_5%)  eq.15 there: "
      "v/v18-1    cv/cv18-1   c2/c218-1")
ok5 = True
for pM in (0.001, 0.01, 0.1, 1.0, 5.0, 10.0):
    p = pM * 1e6
    Ts = brentq(lambda T: float(tc.psat(T)) - p, 273.16, 647.0)
    hl = float(tc.region1(p, Ts)["h"])
    hv = float(tc.region2(p, Ts)["h"])
    T5 = brentq(lambda T: float(tc.region2m(p, T)["h"]) - (hv - 0.05 * (hv - hl)), Ts - 150.0, Ts)
    a, b = tc.region2(p, T5), tc.region2m(p, T5)
    ok5 &= float(b["cv"]) > 0 and float(b["kT"]) > 0 and float(b["c2"]) > 0
    Sx = "   (T < 273.15)" if T5 < 273.15 else f"{p / float(tc.psat(T5)):12.3f}   "
    print(f"      {pM:6.3f}   {Ts:8.2f}  {T5:8.2f}   {Ts - T5:8.2f}     {Sx}"
          f"          {float(a['v'] / b['v'] - 1):+9.2e}  {float(a['cv'] / b['cv'] - 1):+9.2e}"
          f"  {float(a['c2'] / b['c2'] - 1):+9.2e}")
chk.ok(ok5, "eq. 18 is thermodynamically stable (c_v, kappa_T, c^2 > 0) on the whole 5 % moisture line")

print("  Mismatch eq. 18 - eq. 15 on the saturation line:")
mx = dict(v=0.0, cp=0.0, cv=0.0, c2=0.0, g=0.0, s=0.0, h=0.0)
for T in np.linspace(273.16, 584.14, 200):
    ps = float(tc.psat(T))
    a, b = tc.region2(ps, T), tc.region2m(ps, T)
    for k in ("v", "cp", "cv", "c2"):
        mx[k] = max(mx[k], abs(float(b[k] / a[k] - 1)))
    for k in ("g", "s", "h"):
        mx[k] = max(mx[k], abs(float(b[k] - a[k])))
print("      max over 273.16..584.15 K:  " + "  ".join(
    f"|d{k}|/{k}={mx[k]:.1e}" for k in ("v", "cp", "cv", "c2"))
    + f"  |dg|={mx['g']:.1f} J/kg  |ds|={mx['s']:.3f} J/(kg K)  |dh|={mx['h']:.0f} J/kg")
chk.ok(1.0 < mx["g"] < 40.0 and 1e-3 < mx["cp"] < 2e-2,
       "eq. 15 and eq. 18 do NOT join continuously on the saturation line "
       f"(|dg| up to {mx['g']:.0f} J/kg, |dc_p|/c_p up to {100 * mx['cp']:.1f} %)")

# ---------------------------------------------------------------------------
# 4. region 3
# ---------------------------------------------------------------------------
print("  Region 3 isotherms: mechanical spinodals, Maxwell pressure vs region 4:")
ok3 = True
okc = True
for T in (623.15, 630.0, 640.0, 645.0, 646.0):
    rho = np.linspace(60.0, 700.0, 64001)
    st = tc.region3(rho, T)
    neg = np.where(st["dpdrho_T"] <= 0)[0]
    rv_sp, rl_sp = rho[neg[0]], rho[neg[-1]]
    p_lo, p_hi = float(st["p"][neg[-1]]), float(st["p"][neg[0]])

    def roots(p):
        rv = brentq(lambda r: float(tc.region3(r, T)["p"]) - p, 40.0, rv_sp)
        rl = brentq(lambda r: float(tc.region3(r, T)["p"]) - p, rl_sp, 800.0)
        return rv, rl

    def dg(p):
        rv, rl = roots(p)
        return float(tc.region3(rl, T)["g"] - tc.region3(rv, T)["g"])

    pm = brentq(dg, p_lo + 1e-6 * (p_hi - p_lo), p_hi - 1e-6 * (p_hi - p_lo), xtol=1e-3)
    ps = float(tc.psat(T))
    ok3 &= abs(pm / ps - 1) < 1e-4
    okc &= bool(np.all(st["c2"] > 0)) and bool(np.all(st["cv"] > 0))
    cmin = float(np.sqrt(st["c2"][neg[0]:neg[-1] + 1].min()))
    print(f"      T={T:7.2f}  spinodal rho_v={rv_sp:6.1f} (p={p_hi / 1e6:7.3f} MPa)  rho_l={rl_sp:6.1f} "
          f"(p={p_lo / 1e6:7.3f} MPa)  p_Maxwell/p_sat-1={pm / ps - 1:+.1e}  min c inside loop={cmin:.0f} m/s")
chk.ok(ok3, "region 3: Maxwell construction reproduces the region-4 saturation pressure within 1e-4")
chk.ok(okc, "region 3: c^2 > 0 and c_v > 0 across the whole van der Waals loop "
            "(hyperbolic although not thermodynamically stable, R3.5)")
print("  Region 3 continued below 623.15 K, pressure at the IF97 saturation densities:")
for T in (600.0, 580.0, 550.0):
    ps = float(tc.psat(T))
    pl = float(tc.region3(tc.region1(ps, T)["rho"], T)["p"])
    pv = float(tc.region3(tc.region2(ps, T)["rho"], T)["p"])
    print(f"      T={T:.0f} K: p_sat={ps / 1e6:.3f}  p_3(rho')={pl / 1e6:.3f}  p_3(rho'')={pv / 1e6:.3f} MPa")
chk.ok(abs(float(tc.region3(tc.region1(float(tc.psat(550.0)), 550.0)["rho"], 550.0)["p"])
           - float(tc.psat(550.0))) > 10e6,
       "region 3 cannot be continued far below 623.15 K (liquid branch off by > 10 MPa at 550 K)")

print("  Mismatch region 3 - region 1 on the boundary T = 623.15 K (same p, p_sat = 16.529..100 MPa, 400 points):")
m13 = {}
for pM in np.linspace(float(tc.psat(623.15)) / 1e6, 100.0, 400):
    p = pM * 1e6
    a1 = tc.region1(p, 623.15)
    r3 = brentq(lambda r: float(tc.region3(r, 623.15)["p"]) - p, 520.0, 900.0, xtol=1e-10)
    b3 = tc.region3(r3, 623.15)
    for k in ("v", "cp", "cv", "c2"):
        m13[k] = max(m13.get(k, 0.0), abs(float(b3[k] / a1[k] - 1)))
    for k in ("s", "g", "h"):
        m13[k] = max(m13.get(k, 0.0), abs(float(b3[k] - a1[k])))
print("      max:  " + "  ".join(f"|d{k}|/{k}={m13[k]:.1e}" for k in ("v", "cp", "cv", "c2"))
      + f"  |dg|={m13['g']:.1f} J/kg  |ds|={m13['s']:.3f} J/(kg K)  |dh|={m13['h']:.0f} J/kg")
chk.ok(1e-5 < m13["v"] < 1e-4 and 1e-3 < m13["c2"] < 2e-2 and 0.01 < m13["s"] < 0.2,
       "regions 1 and 3 do NOT join continuously at 623.15 K "
       f"(|dv|/v = {m13['v']:.1e}, |dc2|/c2 = {m13['c2']:.1e}, |ds| = {m13['s']:.3f} J/(kg K))")

# ---------------------------------------------------------------------------
# 5. internal consistency of IF97 on the saturation line
# ---------------------------------------------------------------------------
print("  Maxwell condition g_1 = g_2 vs region 4:")
worst_p = worst_g = worst_T = 0.0
for T in np.linspace(273.16, 623.15, 141):
    ps = float(tc.psat(T))
    pm = brentq(lambda p: float(tc.region1(p, T)["g"] - tc.region2(p, T)["g"]), 0.98 * ps, 1.02 * ps,
                xtol=1e-6 * ps)
    a, b = tc.region1(ps, T), tc.region2(ps, T)
    dgs = float(b["g"] - a["g"])
    worst_p = max(worst_p, abs(pm / ps - 1))
    worst_g = max(worst_g, abs(dgs))
    worst_T = max(worst_T, abs(dgs / float(b["s"] - a["s"])))
print(f"      max |p_Maxwell/p_sat - 1| = {worst_p:.2e},  max |g_2 - g_1|(p_sat, T) = {worst_g:.2f} J/kg,"
      f"  equivalent |dT_sat| = {1e3 * worst_T:.2f} mK")
chk.ok(worst_p < 2e-4 and worst_g < 20.0 and worst_T < 6e-3,
       "IF97 regions 1/2/4 are mutually consistent to ~1e-4 in p_sat, ~10 J/kg in g, a few mK in T_sat "
       "(this, not machine precision, is the accuracy scale the surrogate saturation line must beat)")
chk.finish()
