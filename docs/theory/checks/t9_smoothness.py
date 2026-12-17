"""T9 check: smoothness of the closure set and behaviour at vanishing phase.

 (1) Nucleate boiling law q = B(p) dT_+^m: exponent m >= 2 for 1..15 MPa, so q is C^1 with Lipschitz derivative
     at the onset dT = 0; one-sided derivatives agree there; analytic derivative against finite differences.
 (2) Quadratic laws (interfacial drag, wall friction): C^1 at zero velocity, one-sided derivatives agree.
 (3) Interphase Nusselt function: analytic in the slip velocity (complex-step derivative = finite difference,
     odd derivative vanishes at zero slip).
 (4) Two-pressure saturation temperature: dTs/dp1 = -v1/(s2 - s1), dTs/dp2 = v2/(s2 - s1) against finite differences.
 (5) Vanishing phase: every source of phase k divided by alpha_k stays bounded for alpha_k from 1e-2 to 1e-10.
 (6) Negative controls: the Butterworth fit of Chen's F has a value jump and a derivative jump, the liquid-only wall weight
     min(1, alpha_1/alpha_dry) has a derivative jump.
"""
import math

import numpy as np

from t9_common import (Check, Sat, liq, vap, ts2, PCRIT, NB_LAWS, q_nb, dq_nb, chen_F, wall_weights, wall_friction,
                       drag_coeff, interphase_conductances, churchill_darcy, h_conv, DELTA_FILM, C_D_LEN, NU_INT)

P0 = 6.895e6
DH = 0.0183


def one_sided(f, x0, h):
    """Left and right first derivatives by second-order one-sided differences."""
    left = (3 * f(x0) - 4 * f(x0 - h) + f(x0 - 2 * h)) / (2 * h)
    right = (-3 * f(x0) + 4 * f(x0 + h) - f(x0 + 2 * h)) / (2 * h)
    return left, right


def main():
    c = Check("t9_smoothness")
    s = Sat(P0)

    # ---- (1) boiling law ------------------------------------------------------------------------
    mmin = {law: min(NB_LAWS[law](p)[1] for p in np.linspace(1e6, 15e6, 57)) for law in NB_LAWS}
    c.ok(min(mmin.values()) >= 2.0, "boiling exponent m over 1..15 MPa: " + ", ".join("%s >= %.2f" % kv for kv in mmin.items()))
    for law in NB_LAWS:
        l, r = one_sided(lambda d: float(q_nb(d, P0, law)), 0.0, 1e-4)
        dq = float(dq_nb(2.0, P0, law))
        fd = (float(q_nb(2.0 + 1e-5, P0, law)) - float(q_nb(2.0 - 1e-5, P0, law))) / 2e-5
        scale = float(dq_nb(1.0, P0, law))
        c.ok(abs(l) / scale < 1e-6 and abs(r) / scale < 1e-3 and abs(dq / fd - 1) < 1e-8,
             "%s: one-sided slopes at onset %.1e, %.1e (relative to the slope at 1 K); analytic derivative error %.1e"
             % (law, l / scale, r / scale, abs(dq / fd - 1)))

    # ---- (2) quadratic laws ---------------------------------------------------------------------
    Ci = drag_coeff(0.4, s.rl, s.rg, s.sig, DH)
    l, r = one_sided(lambda u: Ci * abs(u) * u, 0.0, 1e-5)
    c.ok(abs(l) < 1e-3 * Ci and abs(r) < 1e-3 * Ci, "drag force C_i |u_r| u_r: one-sided slopes at zero slip %.1e, %.1e (C_i = %.0f)" % (l, r, Ci))

    def tau1(u):
        return wall_friction(0.7, (s.rl, s.rg), (u, 1.0), (s.mul, s.mug), DH)[0]
    l, r = one_sided(tau1, 0.0, 1e-7)
    lam = -32.0 * s.mul / DH ** 2 * 0.7
    c.ok(abs(l / lam - 1) < 1e-4 and abs(r / lam - 1) < 1e-4,
         "wall friction at rest: one-sided slopes %.5f, %.5f equal the Hagen-Poiseuille value %.5f N s/m4" % (l, r, lam))

    # ---- (3) interphase Nusselt function --------------------------------------------------------
    d = C_D_LEN * s.laplace

    def nu_ext(u):
        Re = s.rl * u * d / s.mul
        return (16.0 + (0.36 * s.prl ** (2.0 / 3.0) * Re) ** 2) ** 0.25
    cs = nu_ext(complex(0.3, 1e-30)).imag / 1e-30
    fd = (nu_ext(0.3 + 1e-6) - nu_ext(0.3 - 1e-6)) / 2e-6
    cs0 = nu_ext(complex(0.0, 1e-30)).imag / 1e-30
    c.ok(abs(cs / fd - 1) < 1e-7 and cs0 == 0.0 and abs(nu_ext(0.0) - 2.0) < 1e-14,
         "interphase Nusselt number: analytic in the slip (complex step vs FD %.1e), zero slope and value 2 at zero slip"
         % abs(cs / fd - 1))
    big = nu_ext(5.0) / (0.6 * math.sqrt(s.rl * 5.0 * d / s.mul) * s.prl ** (1.0 / 3.0))
    c.ok(abs(big - 1) < 1e-3, "interphase Nusselt number tends to 0.6 Re^0.5 Pr^(1/3) at large slip (ratio %.5f at 5 m/s)" % big)

    # ---- (4) two-pressure saturation temperature -------------------------------------------------
    p1, p2 = P0, P0 + 0.5e5
    Ts = ts2(p1, p2)
    L, V = liq(p1, Ts), vap(p2, Ts)
    ds = float(V["s"] - L["s"])
    a1 = -float(L["v"]) / ds
    a2 = float(V["v"]) / ds
    f1 = (ts2(p1 + 50, p2) - ts2(p1 - 50, p2)) / 100
    f2 = (ts2(p1, p2 + 50) - ts2(p1, p2 - 50)) / 100
    c.ok(abs(f1 / a1 - 1) < 1e-5 and abs(f2 / a2 - 1) < 1e-5,
         "dTs/dp1 = -v1/(s2-s1) = %.4e K/Pa, dTs/dp2 = v2/(s2-s1) = %.4e K/Pa (FD errors %.1e, %.1e)"
         % (a1, a2, abs(f1 / a1 - 1), abs(f2 / a2 - 1)))

    # ---- (5) vanishing phase ----------------------------------------------------------------------
    worst = 0.0
    ref = None
    for e in range(2, 11):
        eps = 10.0 ** -e
        row = []
        for a1 in (eps, 1 - eps):            # trace liquid, trace vapour
            a2 = 1 - a1
            w1, w2 = wall_weights(a1, DH)
            q1 = w1 * h_conv(s.rl, 1.0, s.mul, s.kl, s.prl, DH) * 5.0
            q2 = w2 * h_conv(s.rg, 5.0, s.mug, s.kg, s.prg, DH) * 5.0
            gw = w1 * float(q_nb(4.0, P0)) / s.hfg
            tau = wall_friction(a1, (s.rl, s.rg), (1.0, 5.0), (s.mul, s.mug), DH)
            Ci = drag_coeff(a2, s.rl, s.rg, s.sig, DH)
            Hs = interphase_conductances(a2, 4.0, (s.rl, s.rg), (s.mul, s.mug), (s.kl, s.kg), (s.prl, s.prg), s.laplace)
            if a1 < 0.5:      # everything that acts on the trace liquid, per unit alpha_1
                row += [q1 / a1, gw / a1, tau[0] / a1, Ci / a1, Hs[0] / a1, Hs[1] / a1]
            else:             # everything that acts on the trace vapour, per unit alpha_2 (wall evaporation feeds it: bounded source)
                row += [q2 / a2, tau[1] / a2, Ci / a2, Hs[0] / a2, Hs[1] / a2]
        row = np.abs(np.array(row))
        if ref is None:
            ref = row
        worst = max(worst, float(np.max(row / ref)))
        last = float(np.max(np.abs(row / prev - 1))) if e > 2 else np.inf
        prev = row
    c.ok(worst < 1.0 + 0.01 / (4 * DELTA_FILM / DH) and last < 1e-6,
         "sources per unit alpha_k from alpha_k = 1e-2 to 1e-10: largest growth %.3f (limit 1 + 0.01/alpha_dry = %.3f), "
         "change over the last decade %.1e" % (worst, 1.0 + 0.01 / (4 * DELTA_FILM / DH), last))
    a_dry = 4 * DELTA_FILM / DH
    c.ok(abs(a_dry - 5.464e-3) < 1e-5, "wall dry-out scale alpha_dry = 4 delta_c / D_h = %.3e for D_h = 18.3 mm" % a_dry)

    # ---- (6) negative controls ------------------------------------------------------------------
    l = (chen_F(0.1 - 1e-4) - chen_F(0.1 - 3e-4)) / 2e-4
    r = (chen_F(0.1 + 3e-4) - chen_F(0.1 + 1e-4)) / 2e-4
    jump = chen_F(0.1 + 1e-12) - chen_F(0.1)
    c.ok(abs(r - l) > 1.0 and abs(jump) > 1e-4,
         "negative control: Butterworth F at 1/Xtt = 0.1: value jump %.1e, slope %.3f -> %.3f" % (jump, l, r))
    l, r = one_sided(lambda a: min(1.0, a / a_dry), a_dry, 1e-8)
    l2, r2 = one_sided(lambda a: wall_weights(a, DH)[0], a_dry, 1e-8)
    c.ok(abs(r - l) > 100.0 and abs(r2 - l2) < 1e-3 * abs(l2),
         "negative control: min(1, alpha_1/alpha_dry) slope jump %.1f; the rational weight w1 has none (%.1e)" % (abs(r - l), abs(r2 - l2)))
    c.finish()


if __name__ == "__main__":
    main()
