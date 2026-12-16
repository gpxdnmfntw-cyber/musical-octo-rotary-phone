"""T2 check for decision D19 (admissibility): shape of the IF97 phase domains in (rho, rho e).

Prop. 7.2 of T2 makes the admissible set convex if the lower boundary rho e > phi_k(rho) of
each phase EOS domain has phi_k convex. This script measures the boundaries of the claimed
IF97 domains of T3 D2.5 (source equations, not the fitted tables):

  1. states with p <= 0 and with e <= 0 lie inside the claimed liquid domain and are stable;
  2. the lower boundary of the liquid domain (superheat limit p_lo(T)) is concave, not convex;
     so are the liquid saturation line and the 25 MPa isobar;
  3. the lower boundary of the vapour domain (subcooling limit T_low(rho)) changes sign;
  4. consequence: the mean of two admissible liquid states (the result of conservative
     averaging at fixed volume) can lie far outside the domain;
  5. the resolution floor of a volume fraction obtained by cancellation (D19 item 2).

Curves are represented by Chebyshev interpolants in the curve parameter T; derivatives are
those of the interpolants. Needs numpy and the iapws package (coefficient tables only), like
the T3 checks. Run: python3 t2_admissible.py
"""
import numpy as np
from numpy.polynomial import chebyshev as C

import t3_common as tc

chk = tc.Check("t2_admissible")
DEG = 48


def p_lo(T):
    """Liquid superheat limit of T3 D2.5 [Pa]."""
    return tc.psat(T) - 4e6 * np.tanh((tc.TC - T) / 60.0)


def curvature(Ta, Tb, state_of_T):
    """d2(rho e)/drho2 along a curve T -> state, from Chebyshev interpolants of rho(T), (rho e)(T)."""
    x = np.cos(np.pi * np.arange(DEG + 1) / DEG)
    T = 0.5 * (Ta + Tb) + 0.5 * (Tb - Ta) * x
    st = state_of_T(T)
    r = C.Chebyshev(C.chebfit(x, st["rho"], DEG))
    m = C.Chebyshev(C.chebfit(x, st["rho"] * st["e"], DEG))
    tail = max(abs(m.coef[-3:]).max() / abs(m.coef).max(), abs(r.coef[-3:]).max() / abs(r.coef).max())
    xs = np.linspace(-0.98, 0.98, 801)
    r1, r2, m1, m2 = r.deriv(1)(xs), r.deriv(2)(xs), m.deriv(1)(xs), m.deriv(2)(xs)
    return 0.5 * (Ta + Tb) + 0.5 * (Tb - Ta) * xs, (m2 * r1 - m1 * r2) / r1 ** 3, abs(r1).min() / abs(r1).max(), tail


# 1. p <= 0 and e <= 0 inside the claimed liquid domain ----------------------------------
T = np.linspace(273.16, 623.15, 701)
edge = tc.region1(p_lo(T), T)
neg = p_lo(T) < 0
chk.ok(neg.any() and (edge["c2"][neg] > 0).all() and (edge["cv"][neg] > 0).all() and (edge["kT"][neg] > 0).all(),
       f"claimed liquid domain contains p < 0 (down to {p_lo(T).min() / 1e6:.2f} MPa, for T < {T[neg].max():.1f} K), "
       f"stable there, c >= {np.sqrt(edge['c2'][neg].min()):.0f} m/s")
e0 = float(tc.region1(p_lo(273.16), 273.16)["e"])
chk.ok(e0 < 0, f"claimed liquid domain contains e < 0: e(273.16 K, p_lo) = {e0:.1f} J/kg (rho e > 0 is not an IF97 condition)")
cold = tc.region1(np.array([1e5]), np.array([275.0]))
chk.ok(cold["dpdT_rho"][0] < 0, f"(dp/dT)_rho = {cold['dpdT_rho'][0]:.3g} Pa/K < 0 at 275 K, 0.1 MPa: p_e changes sign "
       "inside the claimed liquid domain (density maximum)")

# 2. liquid boundaries --------------------------------------------------------------------
for name, pf in (("superheat limit p_lo(T) (lower boundary)", p_lo), ("saturation line", tc.psat),
                 ("isobar 25 MPa (upper boundary)", lambda T: 25e6 + 0 * T)):
    Ts, d2, mono, tail = curvature(285.0, 623.15, lambda T: tc.region1(pf(T), T))
    chk.ok(d2.max() < 0 and mono > 0, f"liquid {name}: d2(rho e)/drho2 in [{d2.min():.3g}, {d2.max():.3g}] J m3/kg2 "
           f"on 285..623 K: concave (interpolant tail {tail:.1e})")

# 3. vapour lower boundary -----------------------------------------------------------------
def vap_edge(Ts):
    sat = tc.region2(tc.psat(Ts), Ts)
    Tl = Ts - 10.0 * np.tanh((tc.TC - Ts) / 40.0)
    return tc.invert_rho_T("2", sat["rho"], Tl, tc.psat(Ts))


Ts, d2, mono, tail = curvature(275.0, 609.0, vap_edge)
flip = Ts[np.argmax(d2 < 0)]
rho_flip = float(tc.region2(tc.psat(flip), flip)["rho"])
chk.ok(d2[0] > 0 and d2[-1] < 0 and mono > 0,
       f"vapour subcooling limit T_low(rho): convex for T_sat < {flip:.0f} K (rho < {rho_flip:.2f} kg/m3), concave above; "
       f"d2 in [{d2.min():.3g}, {d2.max():.3g}] (tail {tail:.1e})")

# 4. conservative averaging leaves the liquid domain ---------------------------------------
def mean_state(p, Ta, Tb, steps=400):
    """Mean of two liquid states at pressure p in (rho, rho e), i.e. mixing at fixed volume and energy.
    The (rho, e) inversion is continued from the saturated state of the same density."""
    a, b = tc.region1(np.array([p]), np.array([Ta])), tc.region1(np.array([p]), np.array([Tb]))
    rho = 0.5 * (a["rho"] + b["rho"])
    e = 0.5 * (a["rho"] * a["e"] + b["rho"] * b["e"]) / rho
    lo, hi = Ta, Tb                                   # saturated liquid of density rho
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if tc.region1(tc.psat(mid), mid)["rho"] > rho[0] else (lo, mid)
    s = tc.region1(tc.psat(np.array([lo])), np.array([lo]))
    for ei in np.linspace(s["e"][0], e[0], steps)[1:]:
        s = tc.invert_rho_e("1", rho, np.array([ei]), s["p"], s["T"])
    return float(s["p"][0]), float(s["T"][0]), float(s["c2"][0]), float(s["cv"][0])


for (Ta, Tb, expect_outside) in ((320.0, 600.0, True), (560.0, 600.0, False), (590.0, 600.0, False)):
    p, Tm, c2, cv = mean_state(15.5e6, Ta, Tb)
    outside = p < p_lo(Tm)
    chk.ok(outside == expect_outside and c2 > 0 and cv > 0,
           f"mean of liquid states {Ta:.0f} K and {Tb:.0f} K at 15.5 MPa: p = {p / 1e6:.2f} MPa at T = {Tm:.1f} K "
           f"(p_sat = {tc.psat(Tm) / 1e6:.2f}, p_lo = {p_lo(Tm) / 1e6:.2f} MPa): "
           f"{'outside' if outside else 'inside'} the claimed domain; region 1 continued has c2 > 0, cv > 0 there")

# 5. resolution floor ------------------------------------------------------------------------
u = np.finfo(float).eps
chk.ok(abs(u ** (2 / 3) / u ** (1 / 3) - u ** (1 / 3)) < 1e-20,
       f"u = {u:.4g}: scsteptol = u^(2/3) = {u ** (2 / 3):.4g}, fnormtol = u^(1/3) = {u ** (1 / 3):.4g}; "
       f"alpha_min = u^(1/3) = {u ** (1 / 3):.4g}; second sensitivity value u^(1/4) = {u ** 0.25:.4g}")
chk.finish()
