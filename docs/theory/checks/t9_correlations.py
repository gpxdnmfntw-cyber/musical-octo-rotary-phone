"""T9 check: correlation reproduction and comparison at steam generator conditions.

 (1) Published values: Gorenflo reference point (h0 = 5600 W/m2/K at 20 kW/m2, p/pc = 0.1), Butterworth fits of
     Chen's F and S at their printed break points, Jens-Lottes in its original US units against the ranges of
     wall superheat printed in ANL-4627, exact SI conversion of Jens-Lottes (the constants 25 and 62 of the
     textbook SI form), Churchill friction factor against Hagen-Poiseuille and a Colebrook solve.
 (2) Nucleate boiling laws at 6.895 MPa: Gorenflo, Thom, Jens-Lottes, Forster-Zuber (Chen with S = 1), and
     Chen with the Butterworth S; the table that decision T9-D3 quotes.
 (3) Convective enhancement: phase-velocity (liquid-acceleration) factor against Chen's F (T9-D2).
 (4) Two-phase friction: multiplier implied by the momentum-flux wall friction law (T9-D7) and by the wetted-wall
     phase-velocity law, against the homogeneous model, Lockhart-Martinelli-Chisholm (C = 20),
     Mueller-Steinhagen-Heck and Friedel.  The last three are written from the standard textbook forms; their
     original papers were not read (see the chapter's reference list).
 (5) Onset of nucleate boiling: Davis-Anderson superheat and the boiling flux at that superheat (T9-D4).
"""
import math

import numpy as np

from t9_common import (Check, Sat, G0, PCRIT, NB_LAWS, q_nb, h_forster_zuber, chen_S, chen_F, churchill_darcy, churchill_colebrook, h_chen,
                       nb_gorenflo, nb_jens_lottes, nu_dittus_boelter, void_drift_flux)

P_SG = 6.895e6       # Pa, 1000 psia (steady-state.md F4)
Q_AVG = 2001.7e6 / 15205.0   # W/m2, F1 / heat transfer area per SG = 131.6 kW/m2


def colebrook(Re, rr=0.0, cc=3.7):
    f = 0.02
    for _ in range(100):
        f = (-2.0 * math.log10(rr / cc + 2.51 / (Re * math.sqrt(f)))) ** -2
    return f


def main():
    c = Check("t9_correlations")
    s = Sat(P_SG)

    # ---- (1) published values ------------------------------------------------------------------
    B, m = nb_gorenflo(0.1 * PCRIT)
    q0 = 20000.0
    dT0 = (q0 / B) ** (1.0 / m)
    c.ok(abs(q0 / dT0 / 5600.0 - 1.0) < 5e-3,
         "Gorenflo reference point: h(q = 20 kW/m2, p/pc = 0.1) = %.1f W/m2/K (printed 5600; F_P(0.1) = %.4f)"
         % (q0 / dT0, q0 / dT0 / 5600.0))
    c.ok(abs(chen_S(69.999999) - 0.0797) < 5e-5 and abs(chen_S(32.5) - chen_S(32.4999999)) < 1e-3,
         "Butterworth S: S(70-) = %.4f (printed constant 0.0797); jump at Re_tp = 32.5: %.1e"
         % (chen_S(69.999999), abs(chen_S(32.5) - chen_S(32.4999999))))
    c.ok(abs(chen_F(0.1000001) - 1.0) < 1e-3, "Butterworth F at 1/Xtt = 0.1: %.4f (branch value 1)" % chen_F(0.1000001))

    def jl_us(q_btu, p_psia):
        return 60.0 * (q_btu / 1.0e6) ** 0.25 * math.exp(-p_psia / 900.0)
    lo500, hi500 = jl_us(3.0e4, 500.0), jl_us(1.0e6, 500.0)
    hi2000 = jl_us(2.5e6, 2000.0)
    c.ok(13.0 < lo500 < 15.0 and 30.0 < hi500 < 36.0,
         "Jens-Lottes at 500 psia: %.1f F to %.1f F for 0.03 to 1.0 MBtu/h/ft2 (ANL-4627 prints data from 14 to 33 F)"
         % (lo500, hi500))
    c.ok(3.0 < hi2000 < 10.0, "Jens-Lottes at 2000 psia, 2.5 MBtu/h/ft2: %.1f F (ANL-4627 prints 3 to 10 F)" % hi2000)
    q_si, p_si = 1.0e6, 62.0e5
    Bj, mj = nb_jens_lottes(p_si)
    dT_exact = (q_si / Bj) ** 0.25
    dT_text = 25.0 * 1.0 ** 0.25 * math.exp(-62.0 / 62.0)
    c.ok(abs(dT_exact / dT_text - 1.0) < 2e-3,
         "Jens-Lottes SI form: exact conversion gives %.4f K, textbook constants (25, 62) give %.4f K at 1 MW/m2, 62 bar"
         % (dT_exact, dT_text))
    c.ok(abs(churchill_darcy(100.0) / 0.64 - 1.0) < 1e-6, "Churchill, Re = 100: f = %.6f (64/Re = 0.64)" % churchill_darcy(100.0))
    grid = [10.0 ** (4.0 + 3.0 * i / 600.0) for i in range(601)]
    for rr, expect in ((0.0, 0.0064), (1e-5, 0.0070), (1e-3, 0.0095)):
        worst, at = max((abs(churchill_darcy(Re, rr) / colebrook(Re, rr) - 1.0), Re) for Re in grid)
        c.ok(abs(worst - expect) < 5e-5,
             "Churchill 1977 against Colebrook, eps/D = %g, Re = 1e4..1e7 (601 points): largest deviation %.2f %% at Re = %.3g"
             % (rr, 100 * worst, at))
    grid4 = [10.0 ** (math.log10(4000.0) + 3.4 * i / 600.0) for i in range(601)]
    worst_cc = max(abs(churchill_colebrook(Re) / colebrook(Re, 0.0, 3.71) - 1.0) for Re in grid)
    worst_cc4 = max(abs(churchill_colebrook(Re) / colebrook(Re, 0.0, 3.71) - 1.0) for Re in grid4)
    c.ok(worst_cc < 1e-9 and worst_cc4 < 9e-4 and abs(churchill_colebrook(100.0) / 0.64 - 1.0) < 1e-12,
         "churchill_colebrook (D33 default) against Colebrook (c = 3.71), smooth: %.1e for Re >= 1e4, %.1e for Re >= 4000; f(100) = 64/Re"
         % (worst_cc, worst_cc4))
    # Nu_int (Def. 5.3, Remark 5.3a): slowest conduction mode in a sphere of radius 1 with the surface at the
    # interface temperature, theta = sin(pi r)/r; Nu = h d / k = 2 (-theta'(1)) / mean(theta)
    nq = 20000
    mean = 3.0 * sum(math.sin(math.pi * (i + 0.5) / nq) / ((i + 0.5) / nq) * ((i + 0.5) / nq) ** 2 for i in range(nq)) / nq
    nu_int = 2.0 * math.pi / mean
    c.ok(abs(nu_int / (2.0 * math.pi ** 2 / 3.0) - 1.0) < 1e-8,
         "Nu_int from the slowest conduction mode of a sphere: %.8f (2 pi^2/3 = %.8f)" % (nu_int, 2.0 * math.pi ** 2 / 3.0))

    # ---- (2) nucleate boiling at SG pressure ---------------------------------------------------
    print("  nucleate boiling at %.3f MPa (Ts = %.2f K): wall superheat [K] and coefficient [kW/m2/K]" % (P_SG / 1e6, s.T))
    rows = {}
    for q in (5.0e4, Q_AVG, 3.0e5):
        row = {}
        for law in NB_LAWS:
            Bq, mq = NB_LAWS[law](P_SG)
            dT = (q / Bq) ** (1.0 / mq)
            row[law] = q / dT
        lo, hi = 1e-3, 60.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if h_forster_zuber(mid, s) * mid < q else (lo, mid)
        row["forster-zuber (S=1)"] = q / lo
        rows[q] = row
        print("    q = %6.1f kW/m2: " % (q / 1e3) + ", ".join("%s %.1f" % (k, v / 1e3) for k, v in row.items()))
    r = rows[Q_AVG]
    three = [r["gorenflo"], r["thom"], r["forster-zuber (S=1)"]]
    c.ok(max(three) / min(three) < 1.15,
         "Gorenflo, Thom and Forster-Zuber (S = 1) agree within %.0f %% at the SG mean flux" % (100 * (max(three) / min(three) - 1)))
    c.ok(r["jens-lottes"] < 0.8 * r["gorenflo"],
         "Jens-Lottes is %.0f %% below Gorenflo at the SG mean flux (flux far below its data range)"
         % (100 * (1 - r["jens-lottes"] / r["gorenflo"])))
    # Chen with suppression: representative bundle state G = 630 kg/m2/s, x = 0.15, Dh = 18.3 mm
    G, x, Dh = 630.0, 0.15, 0.0183
    h_chen_s, F, S = h_chen(Q_AVG, s, G, x, Dh)
    h_s1 = h_chen(Q_AVG, s, G, x, Dh, suppression=False)[0]
    print("    Chen at G = 630, x = 0.15, Dh = 18.3 mm: F = %.2f, S = %.3f, h = %.1f kW/m2/K; with S = 1: %.1f kW/m2/K"
          % (F, S, h_chen_s / 1e3, h_s1 / 1e3))
    c.ok(h_chen_s < 0.6 * h_s1, "Chen's suppression factor lowers the SG boiling coefficient by %.0f %% (S = %.2f)"
         % (100 * (1 - h_chen_s / h_s1), S))

    # ---- (3) convective enhancement ------------------------------------------------------------
    print("  convective enhancement at G = 630 kg/m2/s: quality, void (drift flux, bundle), (1-x)^0.8 F_Chen, phase-velocity factor")
    worst = 0.0
    for xq in (0.02, 0.05, 0.1, 0.2, 0.3):
        jg, jl = G * xq / s.rg, G * (1 - xq) / s.rl
        a = void_drift_flux(jg, jl, s.rl, s.rg, s.sig, Dh)
        ix = (xq / (1 - xq)) ** 0.9 * (s.rl / s.rg) ** 0.5 * (s.mug / s.mul) ** 0.1
        f_chen = chen_F(ix) * (1 - xq) ** 0.8          # relative to all-liquid flow at G
        f_pv = ((1 - xq) / (1 - a)) ** 0.8             # Re with the liquid phase velocity
        worst = max(worst, abs(f_pv / f_chen - 1))
        print("    x = %.2f  alpha = %.3f  Chen %.2f  phase-velocity %.2f" % (xq, a, f_chen, f_pv))
    c.ok(worst < 0.45, "phase-velocity factor within %.0f %% of Chen's F over x = 0.02..0.3" % (100 * worst))

    # ---- (4) two-phase friction multiplier -----------------------------------------------------
    print("  friction multiplier phi_lo^2 at G = 630 kg/m2/s, Dh = 18.3 mm, friction factor churchill_colebrook (D33):")
    print("    x, alpha | T9-D7 momentum-flux law | wetted-wall phase-velocity law | homogeneous | LM-Chisholm C=20 | MSH | Friedel")
    f_lo = churchill_colebrook(G * Dh / s.mul)
    f_go = churchill_colebrook(G * Dh / s.mug)
    dp_lo = f_lo * G ** 2 / (2 * Dh * s.rl)
    dp_go = f_go * G ** 2 / (2 * Dh * s.rg)
    r_base, r_fr, r_hem = [], [], []
    for xq in (0.02, 0.05, 0.1, 0.2, 0.3):
        jg, jl = G * xq / s.rg, G * (1 - xq) / s.rl
        a = void_drift_flux(jg, jl, s.rl, s.rg, s.sig, Dh)
        u1, u2 = jl / (1 - a), jg / a
        base = (churchill_colebrook(s.rl * u1 * Dh / s.mul) * (1 - a) * s.rl * u1 ** 2
                + churchill_colebrook(s.rg * u2 * Dh / s.mug) * a * s.rg * u2 ** 2) / (2 * Dh) / dp_lo
        pv = churchill_colebrook(s.rl * u1 * Dh / s.mul) * s.rl * u1 ** 2 / (2 * Dh) / dp_lo
        rho_h = 1.0 / (xq / s.rg + (1 - xq) / s.rl)
        mu_h = 1.0 / (xq / s.mug + (1 - xq) / s.mul)       # McAdams mixture viscosity
        hem = churchill_colebrook(G * Dh / mu_h) * G ** 2 / (2 * Dh * rho_h) / dp_lo
        dp_l = churchill_colebrook(G * (1 - xq) * Dh / s.mul) * (G * (1 - xq)) ** 2 / (2 * Dh * s.rl)
        dp_g = churchill_colebrook(G * xq * Dh / s.mug) * (G * xq) ** 2 / (2 * Dh * s.rg)
        X = math.sqrt(dp_l / dp_g)
        lm = (1 + 20.0 / X + 1 / X ** 2) * dp_l / dp_lo
        msh = ((dp_lo + 2 * (dp_go - dp_lo) * xq) * (1 - xq) ** (1.0 / 3.0) + dp_go * xq ** 3) / dp_lo
        E = (1 - xq) ** 2 + xq ** 2 * s.rl * f_go / (s.rg * f_lo)
        Ff = xq ** 0.78 * (1 - xq) ** 0.224
        H = (s.rl / s.rg) ** 0.91 * (s.mug / s.mul) ** 0.19 * (1 - s.mug / s.mul) ** 0.7
        Fr = G ** 2 / (G0 * Dh * rho_h ** 2)
        We = G ** 2 * Dh / (s.sig * rho_h)
        fri = E + 3.24 * Ff * H / (Fr ** 0.045 * We ** 0.035)
        r_base.append(base / msh)
        r_fr.append(fri / msh)
        r_hem.append(base / hem)
        print("    x = %.2f  alpha = %.3f | %5.2f | %5.2f | %5.2f | %5.2f | %5.2f | %5.2f" % (xq, a, base, pv, hem, lm, msh, fri))
    c.ok(0.45 < min(r_base) and max(r_base) < 0.85,
         "T9-D7 law is %.0f %% to %.0f %% of Mueller-Steinhagen-Heck over x = 0.02..0.3 (documented bias)"
         % (100 * min(r_base), 100 * max(r_base)))
    c.ok(0.75 < min(r_hem) and max(r_hem) < 1.0,
         "T9-D7 law is %.0f %% to %.0f %% of the homogeneous model (it is the homogeneous law with slip)"
         % (100 * min(r_hem), 100 * max(r_hem)))
    c.ok(max(abs(v - 1) for v in r_fr[2:]) < 0.2,
         "Friedel and Mueller-Steinhagen-Heck agree within %.0f %% for x >= 0.1" % (100 * max(abs(v - 1) for v in r_fr[2:])))

    # ---- (5) onset of nucleate boiling ---------------------------------------------------------
    for q in (5.0e4, Q_AVG, 3.0e5):
        dT_onb = math.sqrt(8.0 * s.sig * s.T * q / (s.kl * s.hfg * s.rg))
        frac = float(q_nb(dT_onb, P_SG)) / q
        print("    Davis-Anderson onset superheat at q = %.0f kW/m2: %.3f K; Gorenflo flux there = %.2f %% of q"
              % (q / 1e3, dT_onb, 100 * frac))
    c.ok(frac < 0.02, "boiling flux at the onset superheat is below 2 % of the wall flux at SG pressure")
    c.finish()


if __name__ == "__main__":
    main()
