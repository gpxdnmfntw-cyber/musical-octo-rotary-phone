"""T9 check: steady boiling in a heated vertical channel with the T9 closure set (decisions T9-D1 .. T9-D7).

Model: steady two-phase Baer-Nunziato equations in the limit of instantaneous pressure relaxation
(p1 = p2 = p; T2 section 4, T9 section 6.1), constant area, unknowns y(z) = (alpha2, p, u1, u2, T1, T2):

    d/dz (m_k u_k)                 = +-Gamma
    d/dz (m_k u_k^2) + alpha_k p'  = +-F_i +- Gamma U - m_k g + tau_k
    d/dz (m_k u_k (h_k + u_k^2/2)) = wall heat +- Q +- Gamma (e + U^2/2) +- F_i V - m_k u_k g

integrated upward from a subcooled inlet that carries the residual vapour fraction alpha_min (PLAN.md D6).
Water properties: IAPWS-IF97.  The channel is a representative tube-bundle subchannel, NOT the APR1400 model:
tube outer diameter 19.05 mm (steady-state.md), triangular pitch 25.4 mm (assumed, not in the DCD tables read),
height 9.7 m (half the average tube length), mass flux 630 kg/m2/s (assumed, recirculation ratio about 4).

Reference solutions:
 (R1) total mass flux constant; total energy flux = inlet value + wall heat - potential energy (exact);
      mixture momentum balance (exact);
 (R2) exit flow quality against the equilibrium quality of the energy balance; the difference falls in
      proportion to 1/rate when the interphase conductances are multiplied by 10 and 100;
 (R3) void fraction against the drift-flux relation alpha = j_g / (j + V_gj(alpha)) with C0 = 1, to which
      the drag law reduces without wall friction and acceleration;
 (R4) independence of the residual fraction alpha_min.
Sensitivities (imposed primary temperature): duty, exit quality, mean void and fluid mass against each closure,
including the alternative of decision T9-D4 in which the convective wall heat is sensible heat of the liquid.
"""
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from t9_common import (Check, Sat, G0, liq, vap, ts2, NB_LAWS, wall_weights, wall_friction, h_conv, drag_coeff,
                       wall_heat, onset_superheat,
                       interphase_conductances, t2_rates_from_conductances, xg_affinity, void_drift_flux)

D_TUBE = 0.01905
PITCH = 0.0254
A_SUB = math.sqrt(3.0) / 4.0 * PITCH ** 2 - math.pi * D_TUBE ** 2 / 8.0     # flow area per half tube (triangular cell)
P_HEAT = math.pi * D_TUBE / 2.0
AW = P_HEAT / A_SUB            # heated surface per unit fluid volume, 1/m
DH = 4.0 / AW                  # hydraulic (= heated) diameter
LEN = 9.7
G_FLUX = 630.0
P_IN = 6.95e6
DT_SUB = 5.0


class Case:
    def __init__(self, **kw):
        self.law = "gorenflo"
        self.rate = 1.0        # multiplier on the interphase conductances H1, H2
        self.drag = 1.0        # multiplier on C_i
        self.phi = 1.0         # wall friction multiplier
        self.conv = 1.0        # multiplier on the convective wall coefficient
        self.amin = 1.0e-6
        self.cap = True        # False: all convective heat is sensible heat of the liquid (alternative of T9-D4)
        self.qflux = None      # imposed wall flux [W/m2] or None
        self.Tp_minus_Ts = 17.0
        self.Upw = 1.0 / (3.4e-5 + 6.5e-5)   # primary film + tube wall, referred to the outer surface (t9_sg_budget.py)
        self.G = G_FLUX
        self.__dict__.update(kw)


def rhs_factory(case, sat0):
    mu = (sat0.mul, sat0.mug)
    kk = (sat0.kl, sat0.kg)
    pr = (sat0.prl, sat0.prg)
    Tp = sat0.T + case.Tp_minus_Ts
    cache = {"Ts": sat0.T}

    def closures(y):
        a2, p, u1, u2, T1, T2 = y[:6]
        a1 = 1.0 - a2
        L, V = liq(p, T1), vap(p, T2)
        Ts = ts2(p, p, cache["Ts"])
        cache["Ts"] = Ts
        Ls, Vs = liq(p, Ts), vap(p, Ts)
        r1, r2 = float(L["rho"]), float(V["rho"])
        h1, h2, h1s, h2s = float(L["h"]), float(V["h"]), float(Ls["h"]), float(Vs["h"])
        w = wall_weights(a1, DH)
        hc1 = case.conv * h_conv(r1, u1, mu[0], kk[0], pr[0], DH)
        hc2 = case.conv * h_conv(r2, u2, mu[1], kk[1], pr[1], DH)
        B, m = NB_LAWS[case.law](p)
        delta = onset_superheat(hc1, Ts, sat0.sig, kk[0], h2s - h1s, r2) if case.cap else 1e300

        def flux(Tw):
            return sum(wall_heat(Tw, T1, T2, Ts, hc1, hc2, w, B, m, delta))

        if case.qflux is None:
            Tw = brentq(lambda t: flux(t) - case.Upw * (Tp - t), min(T1, T2, Ts) - 100.0, Tp + 100.0, xtol=1e-11, rtol=1e-14)
        else:
            Tw = brentq(lambda t: flux(t) - case.qflux, min(T1, T2, Ts) - 100.0, Ts + 400.0, xtol=1e-11, rtol=1e-14)
        q1, q2, qe = wall_heat(Tw, T1, T2, Ts, hc1, hc2, w, B, m, delta)
        gw = AW * qe / (h2s - h1)
        H1, H2 = interphase_conductances(a2, u2 - u1, (r1, r2), mu, kk, pr, sat0.laplace, case.rate)
        KT, nu, om = t2_rates_from_conductances(H1, H2, Ts, h2s - h1s)
        Q = KT * (T2 - T1)
        g12 = nu * xg_affinity(L, V, Ls, Vs, om, u1, u2)
        eI = om * h1s + (1.0 - om) * h2s
        U = (T2 * u1 + T1 * u2) / (T1 + T2)
        Fi = case.drag * drag_coeff(a2, r1, r2, sat0.sig, DH) * abs(u2 - u1) * (u2 - u1)
        tau = wall_friction(a1, (r1, r2), (u1, u2), mu, DH, case.phi)
        return dict(L=L, V=V, Ts=Ts, Tw=Tw, q=(q1, q2, qe), gw=gw, g12=g12, Q=Q, eI=eI, U=U, Fi=Fi, tau=tau,
                    h2s=h2s, h1s=h1s, r=(r1, r2), h=(h1, h2), H=(H1, H2))

    def rhs(z, y):
        a2, p, u1, u2, T1, T2 = y[:6]
        if not (np.all(np.isfinite(y)) and 0.0 < a2 < 1.0 and 400.0 < T1 < 640.0 and 400.0 < T2 < 900.0 and 1e6 < p < 2e7):
            return np.full(10, np.nan)      # rejected trial state of the implicit integrator: step is reduced
        try:
            c = closures(y)
        except ValueError:
            return np.full(10, np.nan)
        L, V = c["L"], c["V"]
        M = np.zeros((6, 6))
        S = np.zeros(6)
        for k, (ph, a, u, T, sgn) in enumerate(((L, 1.0 - a2, u1, T1, -1.0), (V, a2, u2, T2, 1.0))):
            rho, kT, beta, cp, v = float(ph["rho"]), float(ph["kT"]), float(ph["alpha"]), float(ph["cp"]), float(ph["v"])
            Hk = float(ph["h"]) + 0.5 * u * u
            m = a * rho
            mass = np.array([u * rho * sgn, a * u * rho * kT, 0.0, 0.0, 0.0, 0.0])
            mass[2 + k] = m
            mass[4 + k] = -a * u * rho * beta
            mom = u * mass
            mom[2 + k] += m * u
            mom[1] += a
            en = Hk * mass
            en[1] += m * u * v * (1.0 - beta * T)
            en[2 + k] += m * u * u
            en[4 + k] += m * u * cp
            M[k], M[2 + k], M[4 + k] = mass, mom, en
        q1, q2, qe = c["q"]
        gw, g12, Q, eI, U, Fi, tau = c["gw"], c["g12"], c["Q"], c["eI"], c["U"], c["Fi"], c["tau"]
        V_i = U
        m1, m2 = (1.0 - a2) * c["r"][0], a2 * c["r"][1]
        S[0] = g12 - gw
        S[1] = -g12 + gw
        S[2] = Fi + g12 * U - gw * u1 - m1 * G0 + tau[0]
        S[3] = -Fi - g12 * U + gw * u1 - m2 * G0 + tau[1]
        S[4] = AW * q1 + Q + g12 * (eI + 0.5 * U * U) - gw * (c["h"][0] + 0.5 * u1 * u1) + Fi * V_i - m1 * u1 * G0
        S[5] = AW * q2 - Q - g12 * (eI + 0.5 * U * U) + gw * (c["h2s"] + 0.5 * u1 * u1) - Fi * V_i - m2 * u2 * G0
        dy = np.linalg.solve(M, S)
        extra = [AW * (q1 + q2 + qe), (m1 + m2) * G0 - tau[0] - tau[1], m1 + m2, a2]
        return np.concatenate([dy, extra])

    return rhs, closures


def fluxes(y):
    a2, p, u1, u2, T1, T2 = y[:6]
    L, V = liq(p, T1), vap(p, T2)
    m1, m2 = (1 - a2) * float(L["rho"]), a2 * float(V["rho"])
    return dict(F1=m1 * u1, F2=m2 * u2, mom=m1 * u1 ** 2 + m2 * u2 ** 2,
                en=m1 * u1 * (float(L["h"]) + 0.5 * u1 ** 2) + m2 * u2 * (float(V["h"]) + 0.5 * u2 ** 2),
                h=(m1 * u1 * float(L["h"]) + m2 * u2 * float(V["h"])) / (m1 * u1 + m2 * u2))


def run(case):
    sat0 = Sat(P_IN)
    rhs, closures = rhs_factory(case, sat0)
    T1 = sat0.T - DT_SUB
    u1 = case.G / ((1 - case.amin) * float(liq(P_IN, T1)["rho"]) + case.amin * sat0.rg)
    y0 = np.array([case.amin, P_IN, u1, u1, T1, sat0.T, 0.0, 0.0, 0.0, 0.0])
    atol = np.array([1e-13, 1e-2, 1e-9, 1e-9, 1e-8, 1e-8, 1e-3, 1e-6, 1e-7, 1e-10])
    sol = solve_ivp(rhs, (0.0, LEN), y0, method="Radau", rtol=1e-9, atol=atol, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    yL = sol.y[:, -1]
    f0, fL = fluxes(y0), fluxes(yL)
    satL = Sat(yL[1])
    out = dict(sol=sol, closures=closures, y0=y0, yL=yL, f0=f0, fL=fL, sat0=sat0, satL=satL, nfev=sol.nfev)
    out["x"] = fL["F2"] / (fL["F1"] + fL["F2"])
    out["x_eq"] = (fL["h"] - satL.hl) / satL.hfg
    out["duty"] = yL[6] / AW / LEN                 # mean wall flux, W/m2
    out["mass"] = yL[8]                            # kg per m2 of flow area
    out["void"] = yL[9] / LEN
    out["dp"] = y0[1] - yL[1]
    return out


def main():
    c = Check("t9_channel")
    print("  channel: D_h = %.2f mm, heated surface per volume %.1f 1/m, L = %.1f m, G = %.0f kg/m2/s, p_in = %.2f MPa, inlet subcooling %.0f K"
          % (1e3 * DH, AW, LEN, G_FLUX, P_IN / 1e6, DT_SUB))

    # ---- imposed flux: exact balances ------------------------------------------------------------
    q0 = 2001.7e6 / 15205.0
    base = run(Case(qflux=q0))
    f0, fL, yL = base["f0"], base["fL"], base["yL"]
    G = f0["F1"] + f0["F2"]
    e_mass = abs(fL["F1"] + fL["F2"] - G) / G
    e_en = abs(fL["en"] - f0["en"] - AW * q0 * LEN + G * G0 * LEN) / (AW * q0 * LEN)
    e_mom = abs(fL["mom"] - f0["mom"] + (yL[1] - base["y0"][1]) + yL[7]) / base["dp"]
    c.ok(e_mass < 1e-7, "mass flux constant along the channel: relative error %.1e" % e_mass)
    c.ok(e_en < 1e-7, "energy flux = inlet + wall heat - potential energy: relative error %.1e" % e_en)
    c.ok(e_mom < 1e-6, "mixture momentum balance: relative error %.1e of the pressure drop (%.1f kPa)" % (e_mom, base["dp"] / 1e3))
    c.ok(abs(base["duty"] / q0 - 1) < 1e-8, "integrated wall heat equals the imposed flux: %.1e" % abs(base["duty"] / q0 - 1))
    print("    exit: quality %.4f (equilibrium %.4f), void %.4f, T1 - Ts = %+.3f K, T2 - Ts = %+.3f K, slip u2/u1 = %.3f"
          % (base["x"], base["x_eq"], yL[0], yL[4] - base["satL"].T, yL[5] - base["satL"].T, yL[3] / yL[2]))

    # ---- (R2) approach to equilibrium ------------------------------------------------------------
    d = []
    for rate in (1.0, 10.0, 100.0):
        r = base if rate == 1.0 else run(Case(qflux=q0, rate=rate))
        d.append((r["x_eq"] - r["x"], r["yL"][4] - r["satL"].T))
        print("    interphase rate x %5.0f: x_eq - x = %.3e, exit liquid superheat %.4f K" % (rate, d[-1][0], d[-1][1]))
    c.ok(0 < d[2][0] < d[1][0] < d[0][0] and d[0][0] < 1e-3,
         "exit quality below the equilibrium quality by %.1e, %.1e, %.1e for rate x 1, 10, 100 (monotone, < 1e-3)"
         % (d[0][0], d[1][0], d[2][0]))
    c.ok(0 < d[2][1] < d[1][1] < d[0][1] < 0.2, "exit liquid superheat %.3f K, %.3f K, %.3f K (monotone, < 0.2 K)" % (d[0][1], d[1][1], d[2][1]))
    nocap = run(Case(qflux=q0, cap=False))
    c.ok(nocap["yL"][4] - nocap["satL"].T > 1.0,
         "alternative of T9-D4 (all convective heat to the liquid as sensible heat): exit liquid superheat %.2f K, x_eq - x = %.1e"
         % (nocap["yL"][4] - nocap["satL"].T, nocap["x_eq"] - nocap["x"]))

    # ---- (R3) drift flux -------------------------------------------------------------------------
    worst = 0.0
    for z in (3.0, 5.0, 7.0, 9.0):
        y = base["sol"].sol(z)
        f = fluxes(y)
        s = Sat(y[1])
        L, V = liq(y[1], y[4]), vap(y[1], y[5])
        a_df = void_drift_flux(f["F2"] / float(V["rho"]), f["F1"] / float(L["rho"]), float(L["rho"]), float(V["rho"]), s.sig, DH)
        worst = max(worst, abs(y[0] - a_df))
        print("    z = %.1f m: void %.4f, drift-flux relation %.4f, T_w - T_s = %.2f K" % (z, y[0], a_df, base["closures"](y)["Tw"] - s.T))
    c.ok(worst < 0.03, "void fraction within %.3f of the drift-flux relation (difference: wall friction and acceleration)" % worst)

    # ---- (R4) residual fraction --------------------------------------------------------------------
    r4 = [run(Case(qflux=q0, amin=a)) for a in (1e-4, 1e-8)]
    dm = max(abs(r["mass"] / base["mass"] - 1) for r in r4)
    dx = max(abs(r["x"] - base["x"]) for r in r4)
    c.ok(dm < 1e-4 and dx < 1e-5, "alpha_min = 1e-4, 1e-6, 1e-8: fluid mass changes by %.1e (relative), exit quality by %.1e" % (dm, dx))

    # ---- sensitivities with imposed primary temperature --------------------------------------------
    ref = run(Case())
    print("  sensitivities, primary temperature T_s + 17 K imposed behind the primary film and tube wall:")
    print("    reference: mean flux %.1f kW/m2, exit quality %.4f, mean void %.4f, fluid mass %.1f kg per m2 flow area, dp %.2f kPa"
          % (ref["duty"] / 1e3, ref["x"], ref["void"], ref["mass"], ref["dp"] / 1e3))
    cases = [("boiling law Thom", dict(law="thom")), ("boiling law Jens-Lottes", dict(law="jens-lottes")),
             ("convective coefficient x 0.7", dict(conv=0.7)), ("convective coefficient x 1.3", dict(conv=1.3)),
             ("interphase conductances x 0.1", dict(rate=0.1)), ("interphase conductances x 10", dict(rate=10.0)),
             ("interfacial drag x 0.5", dict(drag=0.5)), ("interfacial drag x 2", dict(drag=2.0)),
             ("wall friction x 2", dict(phi=2.0)), ("mass flux x 0.9", dict(G=0.9 * G_FLUX)),
             ("T9-D4 alternative (no cap)", dict(cap=False)), ("no cap, conductances x 10", dict(cap=False, rate=10.0))]
    res = {}
    for name, kw in cases:
        r = run(Case(**kw))
        res[name] = (r["duty"] / ref["duty"] - 1, r["x"] - ref["x"], r["void"] - ref["void"], r["mass"] / ref["mass"] - 1, r["dp"] / ref["dp"] - 1)
        print("    %-32s duty %+6.2f %%  exit quality %+.4f  mean void %+.4f  mass %+6.2f %%  dp %+6.1f %%"
              % ((name, 100 * res[name][0]) + res[name][1:3] + (100 * res[name][3], 100 * res[name][4])))
    c.ok(abs(res["boiling law Jens-Lottes"][0]) > 0.01,
         "the boiling law changes the duty at fixed primary temperature by more than 1 %% (Jens-Lottes: %+.1f %%)"
         % (100 * res["boiling law Jens-Lottes"][0]))
    c.ok(max(abs(res["interfacial drag x 0.5"][3]), abs(res["interfacial drag x 2"][3])) > 0.01,
         "the drag law changes the fluid mass in the bundle by more than 1 %% (x 0.5: %+.1f %%, x 2: %+.1f %%)"
         % (100 * res["interfacial drag x 0.5"][3], 100 * res["interfacial drag x 2"][3]))
    c.ok(max(abs(res[n][0]) for n in ("interphase conductances x 0.1", "interphase conductances x 10")) < 0.005,
         "interphase conductances x 0.1 and x 10 change the duty by %+.2f %% and %+.2f %% (below 0.5 %%)"
         % (100 * res["interphase conductances x 0.1"][0], 100 * res["interphase conductances x 10"][0]))
    d_nc = res["no cap, conductances x 10"][0] - res["T9-D4 alternative (no cap)"][0]
    c.ok(abs(d_nc) > 0.01, "without the cap of T9-D4 the same factor 10 changes the duty by %+.2f %%" % (100 * d_nc))
    c.finish()


if __name__ == "__main__":
    sys.exit(main())
