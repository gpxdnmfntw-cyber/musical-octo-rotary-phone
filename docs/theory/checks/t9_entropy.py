"""T9 check: sign of the entropy production of every source of the closure set, with negative controls.

Thermodynamics: IAPWS-IF97 (regions 1 and 2, including superheated liquid and subcooled vapour), so the
inequalities are tested with a real, non-ideal equation of state.  Random states around 6.9 MPa.

 (1) wall convection to each phase (Prop. 2.1) and the capped partition of the liquid convective flux between
     sensible heat and evaporation (Prop. 3.4);
 (2) wall evaporation process W (Prop. 2.3): exact production against the bound
        sigma_W >= Gamma_w (h2s - h1)(1/Ts - 1/Tw) + Gamma_w (u1 - u2)^2 / (2 T2),
     with two-pressure saturation temperature Ts(p1, p2); negative controls: vapour created at its bulk
     enthalpy, and saturation temperature taken at the liquid pressure alone;
 (3) wall friction (Prop. 4.1); negative control: a mixture gradient distributed by volume fraction in
     countercurrent flow;
 (4) interfacial drag (Prop. 5.1); negative control: drag on the profile-slip velocity C1 u2 - C0 u1;
 (5) interphase heat and mass transfer in the T2 form (Prop. 5.4): linear response equals the two-resistance
     interface model, production is non-negative far from equilibrium;
 (6) all sources together in random two-pressure, two-velocity, two-temperature states.
"""
import numpy as np

from t9_common import (Check, Sat, liq, vap, ts2, tsat, q_nb, wall_weights, wall_friction, drag_coeff, wall_heat, onset_superheat, NB_LAWS,
                       interphase_conductances, t2_rates_from_conductances, xg_affinity, h_conv)

P0 = 6.895e6
RNG = np.random.default_rng(90)


def sigma_wall_evap(L, V, Tw, Ts, V_s, gam, u1, u2):
    """Exact production of process W per unit volume: liquid leaves at (h1, u1), vapour is created at (h2s, u1)."""
    h2s = float(V_s["h"])
    d2 = gam * (h2s - float(V["g"]) + 0.5 * (u1 - u2) ** 2) / float(V["T"])
    d1 = -gam * float(L["s"])
    dw = -gam * (h2s - float(L["h"])) / Tw
    return d1 + d2 + dw


def main():
    c = Check("t9_entropy")
    sat = Sat(P0)
    Dh = 0.0183

    # ---- (1) wall convection -------------------------------------------------------------------
    worst = np.inf
    for _ in range(2000):
        Tw = sat.T + RNG.uniform(-40, 40)
        T1 = sat.T + RNG.uniform(-60, 10)
        T2 = sat.T + RNG.uniform(-5, 40)
        a1 = RNG.uniform(0, 1)
        w1, w2 = wall_weights(a1, Dh)
        q1 = w1 * 9.0e3 * (Tw - T1)
        q2 = w2 * 1.0e3 * (Tw - T2)
        worst = min(worst, q1 * (1 / T1 - 1 / Tw) + q2 * (1 / T2 - 1 / Tw))
    c.ok(worst >= 0.0, "wall convection: min production over 2000 states = %.3e W/m2/K (>= 0)" % worst)
    # negative control: Chen's macro term written with (Tw - Ts) heats a liquid that is hotter than the wall
    Tw, T1 = sat.T + 1.0, sat.T + 3.0
    q1 = 9.0e3 * (Tw - sat.T)
    c.ok(q1 * (1 / T1 - 1 / Tw) < 0.0,
         "negative control: convection driven by (Tw - Ts) into a liquid hotter than the wall produces %.2e < 0"
         % (q1 * (1 / T1 - 1 / Tw)))

    # capped partition (Def. 3.3, Prop. 3.4): liquid sensible flux + evaporation, lower bound of the production
    worst, neg1 = np.inf, 0
    for _ in range(4000):
        Ts = sat.T
        Tw = Ts + RNG.uniform(-10, 25)
        T1 = Ts + RNG.uniform(-40, 30)
        hc = 10.0 ** RNG.uniform(2, 5)
        delta = 10.0 ** RNG.uniform(-3, 1)
        Bn, mn = NB_LAWS["gorenflo"](P0)
        q1, _, qe = wall_heat(Tw, T1, Ts, Ts, hc, 0.0, (1.0, 0.0), Bn, mn, delta)
        lower = q1 * (1 / T1 - 1 / Tw) + qe * (1 / Ts - 1 / Tw)       # Prop. 2.3 bounds the evaporation part from below
        worst = min(worst, lower)
        neg1 += q1 * (1 / T1 - 1 / Tw) < 0
    c.ok(worst >= 0.0 and neg1 > 0,
         "capped wall partition: lower bound of the production >= 0 in 4000 states (min %.2e); "
         "the liquid term alone is negative in %d of them" % (worst, neg1))

    # ---- (2) wall evaporation ------------------------------------------------------------------
    gap, n = np.inf, 0
    smin = np.inf
    for _ in range(4000):
        p1 = P0 + RNG.uniform(-3e5, 3e5)
        p2 = p1 + RNG.uniform(-2e5, 2e5)
        Ts = ts2(p1, p2)
        T1 = Ts + RNG.uniform(-60, 12)
        T2 = Ts + RNG.uniform(-4, 40)
        Tw = Ts + RNG.uniform(0, 30)
        u1, u2 = RNG.uniform(-3, 3), RNG.uniform(-8, 8)
        L, V, Vs = liq(p1, T1), vap(p2, T2), vap(p2, Ts)
        gam = float(q_nb(Tw - Ts, p2)) * 218.7 / float(Vs["h"] - L["h"])
        sg = sigma_wall_evap(L, V, Tw, Ts, Vs, gam, u1, u2)
        bound = gam * float(Vs["h"] - L["h"]) * (1 / Ts - 1 / Tw) + gam * (u1 - u2) ** 2 / (2 * T2)
        scale = gam * float(Vs["h"] - L["h"]) / Ts + 1e-300
        gap = min(gap, (sg - bound) / scale)
        smin = min(smin, sg)
        n += 1
    c.ok(smin >= 0.0 and gap > -1e-9,
         "wall evaporation: %d states, min production %.3e >= 0, min (production - bound)/scale = %.2e" % (n, smin, gap))
    # negative control (a): vapour created at its bulk enthalpy h2 (superheated vapour), Tw just above Ts
    p = P0
    Ts = ts2(p, p)
    L, V, Vs = liq(p, Ts), vap(p, Ts + 30.0), vap(p, Ts)
    Tw = Ts + 0.02
    gam = 1.0
    s_bulk = gam * (float(V["s"]) - float(L["s"]) - float(V["h"] - L["h"]) / Tw)
    s_sat = sigma_wall_evap(L, V, Tw, Ts, Vs, gam, 0.0, 0.0)
    c.ok(s_bulk < 0.0 < s_sat,
         "negative control: vapour created at bulk enthalpy (T2 = Ts + 30 K, Tw = Ts + 0.02 K): %.3e < 0; "
         "at saturation enthalpy: %.3e > 0" % (s_bulk, s_sat))
    # negative control (b): saturation temperature at the liquid pressure only, with p2 > p1
    p1, p2 = P0, P0 + 2.0e5
    Ts_true, Ts_wrong = ts2(p1, p2), ts2(p1, p1)
    Tw = 0.5 * (Ts_true + Ts_wrong)
    lo, hi = sorted((Ts_true, Ts_wrong))
    L, V, Vs = liq(p1, Ts_wrong), vap(p2, Ts_wrong), vap(p2, Ts_wrong)
    s_wrong = sigma_wall_evap(L, V, Tw, Ts_wrong, Vs, 1.0, 0.0, 0.0)
    c.ok(s_wrong < 0.0 and lo < Tw < hi,
         "negative control: Ts(p1) instead of Ts(p1, p2), p2 - p1 = 2 bar (Ts differ by %.3f K): production %.3e < 0"
         % (abs(Ts_true - Ts_wrong), s_wrong))

    # ---- (3) wall friction ---------------------------------------------------------------------
    worst = np.inf
    for _ in range(2000):
        a1 = RNG.uniform(0, 1)
        u = RNG.uniform(-10, 10, 2)
        tau = wall_friction(a1, (sat.rl, sat.rg), u, (sat.mul, sat.mug), Dh, phi=RNG.uniform(0, 3))
        worst = min(worst, min(-u[0] * tau[0], -u[1] * tau[1]))
    c.ok(worst >= 0.0, "wall friction: min of -u_k tau_k over 2000 states (incl. countercurrent) = %.3e >= 0" % worst)
    a1, u = 0.6, (-0.5, 4.0)                      # countercurrent: liquid down, vapour up
    Gm = a1 * sat.rl * u[0] + (1 - a1) * sat.rg * u[1]
    Fw = -0.02 * Gm * abs(Gm) / (2 * Dh * (a1 * sat.rl + (1 - a1) * sat.rg))    # mixture law, opposes net flux
    tau = (a1 * Fw, (1 - a1) * Fw)                                             # distributed by volume fraction
    c.ok(min(-u[0] * tau[0], -u[1] * tau[1]) < 0.0,
         "negative control: mixture gradient split by alpha_k in countercurrent flow: -u_k tau_k = (%.2f, %.2f) W/m3"
         % (-u[0] * tau[0], -u[1] * tau[1]))

    # ---- (4) interfacial drag ------------------------------------------------------------------
    worst = np.inf
    for _ in range(2000):
        a2 = RNG.uniform(0, 1)
        u1, u2 = RNG.uniform(-5, 5), RNG.uniform(-10, 10)
        T1, T2 = sat.T + RNG.uniform(-20, 5), sat.T + RNG.uniform(-2, 20)
        Ci = drag_coeff(a2, sat.rl, sat.rg, sat.sig, Dh)
        f = Ci * abs(u2 - u1) * (u2 - u1)              # force on the liquid
        V = (T2 * u1 + T1 * u2) / (T1 + T2)            # T2 chapter: temperature-weighted interface velocity
        prod = f * (V - u1) / T1 - f * (V - u2) / T2
        worst = min(worst, prod)
    c.ok(worst >= 0.0, "interfacial drag: min production over 2000 states = %.3e >= 0" % worst)
    a2, C0 = 0.4, 1.2
    C1 = (1 - C0 * a2) / (1 - a2)
    u1, u2 = 2.0, 2.2                                  # true slip +0.2 m/s; profile-slip velocity is negative
    vr = C1 * u2 - C0 * u1
    f = drag_coeff(a2, sat.rl, sat.rg, sat.sig, Dh) * abs(vr) * vr
    prod = f * (u2 - u1) / sat.T
    c.ok(vr < 0 and prod < 0.0,
         "negative control: drag on C1 u2 - C0 u1 with C0 = 1.2 (u2 - u1 = +0.2, profile-slip velocity %.3f): production %.2e < 0"
         % (vr, prod))

    # ---- (5) interphase heat and mass transfer -------------------------------------------------
    p = P0
    Ts = ts2(p, p)
    Ls, Vs = liq(p, Ts), vap(p, Ts)
    hfg = float(Vs["h"] - Ls["h"])
    H1, H2 = 3.0e6, 5.0e5
    err = 0.0
    for th1, th2 in ((1e-2, 0.0), (0.0, 1e-2), (1e-2, -1e-2), (-2e-2, 1e-2)):
        L, V = liq(p, Ts + th1), vap(p, Ts + th2)
        KT, nu, om = t2_rates_from_conductances(H1, H2, Ts, hfg)
        Q = KT * (float(V["T"]) - float(L["T"]))                  # heat into the liquid
        G12 = nu * xg_affinity(L, V, Ls, Vs, om)                  # mass into the liquid
        eI = om * float(Ls["h"]) + (1 - om) * float(Vs["h"])
        L1 = -Q - G12 * (eI - float(L["h"]))                      # sensible heat drawn from the liquid
        L2 = Q + G12 * (eI - float(V["h"]))
        sc = H1 * abs(th1) + H2 * abs(th2)
        err = max(err, abs(L1 - H1 * th1) / sc, abs(L2 - H2 * th2) / sc)
    c.ok(err < 2e-3, "T2 form reproduces the two-resistance interface model to first order: max relative error %.1e at 0.01 K" % err)
    worst, ident, ratio, dmin = np.inf, 0.0, 0.0, np.inf
    for _ in range(3000):
        T1, T2 = Ts + RNG.uniform(-40, 10), Ts + RNG.uniform(-5, 40)
        a2 = RNG.uniform(1e-8, 1 - 1e-8)
        u1, u2 = RNG.uniform(-3, 3), RNG.uniform(-8, 8)
        L, V = liq(p, T1), vap(p, T2)
        Hs = interphase_conductances(a2, u2 - u1, (sat.rl, sat.rg), (sat.mul, sat.mug), (sat.kl, sat.kg), (sat.prl, sat.prg), sat.laplace)
        KT, nu, om = t2_rates_from_conductances(Hs[0], Hs[1], Ts, hfg)
        X = xg_affinity(L, V, Ls, Vs, om, u1, u2)
        worst = min(worst, KT * (T2 - T1) ** 2 / (T1 * T2) + nu * X * X)
        # exact remainder of Prop. 5.4 (zero slip): evaporation = (Ts/hfg)(H1 th1/T1 + H2 th2/T2) - nu (d1 - d2)
        d1 = float(L["s"] - Ls["s"]) - float(L["h"] - Ls["h"]) / T1
        d2 = float(V["s"] - Vs["s"]) - float(V["h"] - Vs["h"]) / T2
        evap = -nu * xg_affinity(L, V, Ls, Vs, om)
        closed = Ts / hfg * (Hs[0] * (T1 - Ts) / T1 + Hs[1] * (T2 - Ts) / T2) - nu * (d1 - d2)
        ident = max(ident, abs(evap - closed) / (abs(evap) + abs(closed) + 1e-300))
        ratio = max(ratio, max(d1, d2) / (max(sat.cpl, sat.cpg) * max(abs(T1 - Ts), abs(T2 - Ts)) ** 2 / (2 * Ts ** 2)))
        dmin = min(dmin, d1, d2)
    c.ok(worst >= 0.0, "interphase heat and mass transfer: min production over 3000 states = %.3e >= 0" % worst)
    c.ok(ident < 1e-9, "closed form of the evaporation rate with remainder nu (d1 - d2): relative error %.1e" % ident)
    c.ok(dmin > -1e-9 and ratio < 1.25,
         "remainders are non-negative (min %.1e) and second order: d_k <= %.2f c_p theta^2 / (2 Ts^2)" % (dmin, ratio))

    # ---- (6) everything together ---------------------------------------------------------------
    worst = np.inf
    aw = 218.7
    for _ in range(1500):
        p1 = P0 + RNG.uniform(-3e5, 3e5)
        p2 = p1 + RNG.uniform(-1e5, 1e5)
        Ts = ts2(p1, p2)
        T1, T2 = Ts + RNG.uniform(-50, 8), Ts + RNG.uniform(-3, 30)
        Tw = Ts + RNG.uniform(-30, 25)
        a2 = 10.0 ** RNG.uniform(-8, 0) if RNG.uniform() < 0.5 else 1 - 10.0 ** RNG.uniform(-8, 0)
        a2 = min(max(a2, 1e-8), 1 - 1e-8)
        a1 = 1 - a2
        u1, u2 = RNG.uniform(-3, 3), RNG.uniform(-8, 8)
        L, V, Vs = liq(p1, T1), vap(p2, T2), vap(p2, Ts)
        r = (float(L["rho"]), float(V["rho"]))
        Ls = liq(p1, Ts)
        hfg = float(Vs["h"] - Ls["h"])
        hc1 = h_conv(r[0], u1, sat.mul, sat.kl, sat.prl, Dh)
        hc2 = h_conv(r[1], u2, sat.mug, sat.kg, sat.prg, Dh)
        Bn, mn = NB_LAWS["gorenflo"](p2)
        delta = onset_superheat(hc1, Ts, sat.sig, sat.kl, hfg, r[1])
        q1, q2, qe = wall_heat(Tw, T1, T2, Ts, hc1, hc2, wall_weights(a1, Dh), Bn, mn, delta)
        gam = aw * qe / float(Vs["h"] - L["h"])
        tau = wall_friction(a1, r, (u1, u2), (sat.mul, sat.mug), Dh)
        Ci = drag_coeff(a2, r[0], r[1], sat.sig, Dh)
        Hs = interphase_conductances(a2, u2 - u1, r, (sat.mul, sat.mug), (sat.kl, sat.kg), (sat.prl, sat.prg), sat.laplace)
        KT, nu, om = t2_rates_from_conductances(Hs[0], Hs[1], Ts, hfg)
        X = xg_affinity(L, V, Ls, Vs, om, u1, u2)
        total = (aw * q1 * (1 / T1 - 1 / Tw) + aw * q2 * (1 / T2 - 1 / Tw)
                 + sigma_wall_evap(L, V, Tw, Ts, Vs, gam, u1, u2)
                 - u1 * tau[0] / T1 - u2 * tau[1] / T2
                 + Ci * abs(u2 - u1) ** 3 * 2 / (T1 + T2)
                 + KT * (T2 - T1) ** 2 / (T1 * T2) + nu * X * X
                 + 1.0e-6 * a1 * a2 * (p1 - p2) ** 2 * 2 / (T1 + T2))
        worst = min(worst, total)
    c.ok(worst >= 0.0, "all sources, 1500 random states with alpha2 from 1e-8 to 1 - 1e-8: min total production = %.3e >= 0" % worst)
    c.finish()


if __name__ == "__main__":
    main()
