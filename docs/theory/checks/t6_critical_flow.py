"""T6 check (b), part 2: choking conditions.

 C1  critical mass flux G_c = max_p rho u along the isentrope from a stagnation state, for
       (i) a perfect gas (closed form), (ii) the two-phase mixture with frozen composition (p,T equilibrium),
       (iii) the homogeneous equilibrium mixture (HEM);
     at the maximum the velocity equals the sound speed OF THAT MODEL (Prop. 6.1), and G_frozen > G_HEM
 C2  break as a half-Riemann problem (perfect gas): the exit flux saturates at the sonic value once the
     reservoir pressure is below p_sonic; no critical-flow model and no switching parameter is involved
 C3  resolved relaxing flow (u,p,T-equilibrium mixture with finite-rate mass transfer, relaxation time theta)
     in a converging-diverging nozzle, time-marched with a first-order finite-volume scheme: the mass flow
     saturates when the back pressure is lowered (choking arises from the resolved equations), and the choked
     mass flux moves from the frozen value (theta -> infinity) to the HEM value (theta -> 0)
 C4  licensing-reproduction option (Section 6.6): slip-maximised equilibrium flux, K^3 = v_g/v_f
 C5  subcooled stagnation: the two non-equilibrium throat relations of Def. 6.7(ii) have one root (toy EOS)
 C6  prescribed-flux cap on the half-Riemann break as a complementarity condition in the back pressure
The outlet condition of C3 is decided by the sign of the outgoing characteristic u - c only.
"""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from t6_common import check, finish
import t6_twophase as tp

p0 = 1.0e6
T0 = float(np.real(tp.Tsat(p0)))
a_k = [(f["gam"] - 1) * f["cv"] for f in tp.PH]


# ------------------------------------------------------------------ isentropes
def frozen_state(p, Y, s0):
    """p,T-equilibrium mixture with fixed vapour mass fraction Y on the isentrope s=s0: returns (v, h, T)"""
    Yk = (1 - Y, Y)
    f = lambda T: sum(Yk[k] * tp.s_pT(k, p, T) for k in range(2)) - s0
    T = brentq(f, 150.0, 900.0, xtol=1e-12, rtol=1e-14)
    return sum(Yk[k] / tp.rho_pT(k, p, T) for k in range(2)), sum(Yk[k] * tp.h_pT(k, p, T) for k in range(2)), T


def hem_state(p, s0):
    T = float(np.real(tp.Tsat(p, T0)))
    s = [tp.s_pT(k, p, T) for k in range(2)]
    Y = (s0 - s[0]) / (s[1] - s[0])
    return Y / tp.rho_pT(1, p, T) + (1 - Y) / tp.rho_pT(0, p, T), Y * tp.h_pT(1, p, T) + (1 - Y) * tp.h_pT(0, p, T), T, Y


def critical(state, h0, plo, phi):
    G = lambda p: np.sqrt(max(2 * (h0 - state(p)[1]), 0.0)) / state(p)[0]
    r = minimize_scalar(lambda p: -G(p), bounds=(plo, phi), method="bounded", options=dict(xatol=1e-10 * phi))
    return r.x, G(r.x)


# ------------------------------------------------------------------ C1
g = tp.VAP["gam"]
Tg = 500.0
s0 = tp.s_pT(1, p0, Tg)
h0 = tp.h_pT(1, p0, Tg)
pc, Gc = critical(lambda p: frozen_state(p, 1.0, s0), h0, 0.05 * p0, 0.999 * p0)
Gth = p0 * np.sqrt(g / (a_k[1] * Tg)) * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1)))
check("C1 perfect gas: p*/p0 = (2/(g+1))^(g/(g-1)) and the closed-form critical mass flux",
      abs(pc / p0 - (2 / (g + 1)) ** (g / (g - 1))) < 1e-6 and abs(Gc / Gth - 1) < 1e-9, "p*/p0 = %.5f, G_c = %.1f kg/m2s" % (pc / p0, Gc))

rows = []
ok = True
Gtab = {}
for x0 in (0.02, 0.1, 0.5):
    s0 = x0 * tp.s_pT(1, p0, T0) + (1 - x0) * tp.s_pT(0, p0, T0)
    h0 = x0 * tp.h_pT(1, p0, T0) + (1 - x0) * tp.h_pT(0, p0, T0)
    pf, Gf = critical(lambda p: frozen_state(p, x0, s0), h0, 0.02 * p0, 0.9999 * p0)
    vf, hf, Tf = frozen_state(pf, x0, s0)
    uf, cf = Gf * vf, tp.c_pT(pf, Tf, x0)
    pe, Ge = critical(lambda p: hem_state(p, s0), h0, 0.02 * p0, 0.9999 * p0)
    ve, he, Te, Ye = hem_state(pe, s0)
    ue, ce = Ge * ve, tp.c_hem(pe, Ye)
    ok &= abs(uf / cf - 1) < 1e-4 and abs(ue / ce - 1) < 1e-4 and Gf > Ge
    Gtab[x0] = (Gf, Ge, pf, pe)
    rows.append("x0=%.2f: frozen G=%.0f (p*/p0=%.3f, u/c_pT=%.5f), HEM G=%.0f (p*/p0=%.3f, u/c_HEM=%.5f)" % (x0, Gf, pf / p0, uf / cf, Ge, pe / p0, ue / ce))
check("C1 two-phase, p0 = 1 MPa saturated: at maximum mass flux u = c of the respective model; G_frozen > G_HEM", ok, "; ".join(rows))

# ------------------------------------------------------------------ C2
c0, rho0 = 1.0, 1.4                                   # perfect gas g=1.4, p=1 at rest in the pipe
gg = 1.4
p_son = (2 / (gg + 1)) ** (2 * gg / (gg - 1))         # pressure at the sonic point of the rarefaction from rest


def exit_flux(pres):
    """mass flux at the exit plane x/t=0 of the Riemann problem (pipe state at rest | reservoir at pressure pres <= 1)"""
    ps = max(pres, p_son)                              # the fan ends at pres if u-c<0 there, else the exit sits at its sonic point
    c = c0 * ps ** ((gg - 1) / (2 * gg))
    u = 2 / (gg - 1) * (c0 - c)
    return rho0 * ps ** (1 / gg) * u, u / c


fl = [exit_flux(p)[0] for p in (0.9, 0.6, p_son, 0.2, 0.05, 0.0)]
check("C2 break as half-Riemann problem: exit mass flux increases down to p_sonic = (2/(g+1))^(2g/(g-1)) = %.4f, then constant, exit Mach 1" % p_son,
      fl[0] < fl[1] < fl[2] and max(abs(f - fl[2]) for f in fl[3:]) < 1e-15 and abs(exit_flux(0.1)[1] - 1) < 1e-12,
      "G(p_res=0.9,0.6,p_son,0.2,0.05,0) = " + ", ".join("%.4f" % f for f in fl))

# ------------------------------------------------------------------ C4 (licensing-reproduction option, Section 6.6)
import sympy as sp
x_, K_, vg_, vf_ = sp.symbols("x K v_g v_f", positive=True)
Dm = (x_ * vg_ / K_ + (1 - x_) * vf_) ** 2 * (x_ * K_ ** 2 + 1 - x_)       # G^2 = 2 (h0 - h_E) / Dm for slip ratio K
dD = sp.factor(sp.diff(Dm, K_))
check("C4 slip model with thermal equilibrium: G is stationary in the slip ratio exactly at K^3 = v_g/v_f (and it is a maximum)",
      sp.simplify(dD.subs(K_, (vg_ / vf_) ** sp.Rational(1, 3))) == 0
      and sp.simplify(sp.diff(Dm, K_, 2).subs({K_: 2, vg_: 8, vf_: 1, x_: sp.Rational(1, 3)})) > 0,
      "dD/dK = " + str(dD))


def moody(x0):
    """max over p and K of the slip mass flux for a saturated stagnation state (p0, x0); toy EOS"""
    s0 = x0 * tp.s_pT(1, p0, T0) + (1 - x0) * tp.s_pT(0, p0, T0)
    h0 = x0 * tp.h_pT(1, p0, T0) + (1 - x0) * tp.h_pT(0, p0, T0)

    def G(p):
        v, h, T, Y = hem_state(p, s0)
        vg, vf = 1 / tp.rho_pT(1, p, T), 1 / tp.rho_pT(0, p, T)
        K = (vg / vf) ** (1 / 3)
        return np.sqrt(max(2 * (h0 - h), 0.0) / ((Y * vg / K + (1 - Y) * vf) ** 2 * (Y * K * K + 1 - Y)))
    r = minimize_scalar(lambda p: -G(p), bounds=(0.02 * p0, 0.9999 * p0), method="bounded", options=dict(xatol=1e-10 * p0))
    return r.x, G(r.x)


rows = []
ok = True
for x0 in (0.02, 0.1, 0.5):
    pm, Gm = moody(x0)
    ok &= Gm > Gtab[x0][1]
    rows.append("x0=%.2f: G_slip,max = %.0f (p_t/p0 = %.3f), G_HEM = %.0f, ratio %.2f" % (x0, Gm, pm / p0, Gtab[x0][1], Gm / Gtab[x0][1]))
check("C4 the maximised slip flux exceeds the HEM flux (K = 1) for the same stagnation state (toy EOS)", ok, "; ".join(rows))

# ------------------------------------------------------------------ C5
# subcooled stagnation: non-equilibrium throat relation G^2 = [N (v_gE - v_l0)/(s_gE - s_lE) ds_lE/dp]^-1, N = x_E/0.14,
# together with Bernoulli G^2 = 2 (p0 - p_t)/v_l0   (form stated in [SHHW71] for the model of [HF71]); toy EOS
Tsub = T0 - 20.0
psat0 = brentq(lambda p: float(np.real(tp.Tsat(p, T0))) - Tsub, 0.2 * p0, p0, xtol=1e-6)
vl0, sl0, hl0 = 1 / tp.rho_pT(0, p0, Tsub), tp.s_pT(0, p0, Tsub), tp.h_pT(0, p0, Tsub)


def sat_props(p):
    T = float(np.real(tp.Tsat(p, T0)))
    return 1 / tp.rho_pT(1, p, T), tp.s_pT(0, p, T), tp.s_pT(1, p, T)


def hf_rows(pt):
    vg, sl, sg = sat_props(pt)
    dp_ = 1e-4 * pt
    dsl = (sat_props(pt + dp_)[1] - sat_props(pt - dp_)[1]) / (2 * dp_)
    xE = (sl0 - sl) / (sg - sl)
    N = min(xE / 0.14, 1.0)
    return 2 * (p0 - pt) / vl0, (sg - sl) / (N * (vg - vl0) * dsl), xE


pgrid = np.linspace(0.30, 0.995, 400) * psat0
diff = np.array([hf_rows(p)[0] - hf_rows(p)[1] for p in pgrid])
nroot = int(np.sum(np.diff(np.sign(diff)) != 0))
pt_hf = brentq(lambda p: hf_rows(p)[0] - hf_rows(p)[1], pgrid[0], pgrid[-1], xtol=1e-9 * p0)
G_hf, xE_t = np.sqrt(hf_rows(pt_hf)[0]), hf_rows(pt_hf)[2]


def hem_sub(p):
    """equilibrium isentrope from the subcooled stagnation state"""
    if p >= psat0 * 1.2:
        T = brentq(lambda T: tp.s_pT(0, p, T) - sl0, 200.0, 800.0, xtol=1e-12)
        return 1 / tp.rho_pT(0, p, T), tp.h_pT(0, p, T)
    v, h, T, Y = hem_state(p, sl0)
    if Y <= 0:
        T = brentq(lambda T: tp.s_pT(0, p, T) - sl0, 200.0, 800.0, xtol=1e-12)
        return 1 / tp.rho_pT(0, p, T), tp.h_pT(0, p, T)
    return v, h


pe_s, G_hem_s = critical(hem_sub, hl0, 0.05 * p0, 0.9999 * p0)
G_bern = np.sqrt(2 * (p0 - 0.0) / vl0)
check("C5 subcooled stagnation (20 K): the two non-equilibrium throat relations have exactly one root below p_sat; G_HEM < G_noneq < single-phase Bernoulli bound",
      nroot == 1 and pt_hf < psat0 and 0 < xE_t < 0.14 and G_hem_s < G_hf < G_bern,
      "p_sat(T0)/p0 = %.3f, p_t/p0 = %.3f, x_E,t = %.4f, G = %.0f; G_HEM = %.0f (p_t/p0 = %.3f); Bernoulli to vacuum %.0f kg/m2s"
      % (psat0 / p0, pt_hf / p0, xE_t, G_hf, G_hem_s, pe_s / p0, G_bern))

# ------------------------------------------------------------------ C6
# prescribed-flux cap on the half-Riemann break of C2 as a complementarity condition in the back pressure p_b:
#   min(p_b - p_res, G_cap - G(p_b)) = 0,  G(p_b) = exit flux of the fan ending at max(p_b, p_sonic)
def capped(pres, Gcap):
    Gfree = exit_flux(pres)[0]
    if Gfree <= Gcap:
        return pres, Gfree
    pb = brentq(lambda p: exit_flux(p)[0] - Gcap, p_son, 1.0, xtol=1e-15)
    return pb, exit_flux(pb)[0]


Gson = exit_flux(0.0)[0]
ok = True
for CD in (0.6, 0.8, 1.0):
    Gcap = CD * 0.9 * Gson                               # any prescribed flux; 0.9 G_sonic stands for the tabulated G_c
    pr = np.linspace(1.0, 0.0, 801)
    res = np.array([capped(p, Gcap) for p in pr])
    Gs = res[:, 1]
    comp = np.minimum(res[:, 0] - pr, Gcap - Gs)
    ok &= np.max(np.abs(comp)) < 1e-12 and np.all(np.diff(Gs) > -1e-13) and abs(Gs[-1] - Gcap) < 1e-12 \
        and np.max(np.abs(Gs - np.minimum([exit_flux(p)[0] for p in pr], Gcap))) < 1e-12 and np.max(np.abs(np.diff(Gs))) < 2e-3
check("C6 flux cap as complementarity in the back pressure: mdot = min(mdot_Riemann, C_D A G_c), continuous and monotone in p_res; "
      "uncapped when C_D G_c exceeds the sonic flux", ok and capped(0.0, 1.2 * Gson)[1] == Gson, "C_D = 0.6, 0.8, 1.0 with G_c = 0.9 G_sonic; residual of the complementarity row < 1e-12")

# ------------------------------------------------------------------ C3
pt = np.logspace(3.5, np.log10(4e6), 1500)
Tt = np.real(tp.Tsat(pt, 400.0))
sat = dict(vl=1 / tp.rho_pT(0, pt, Tt), vg=1 / tp.rho_pT(1, pt, Tt))
sat["el"] = tp.e_rp(0, 1 / sat["vl"], pt)
sat["eg"] = tp.e_rp(1, 1 / sat["vg"], pt)
lpt = np.log(pt)
pinf, g1 = tp.LIQ["pinf"], tp.LIQ["gam"]
cv = [tp.LIQ["cv"], tp.VAP["cv"]]
qk = [tp.LIQ["q"], tp.VAP["q"]]


def eos_pT(rho, e, Y):
    """p,T of the p,T-equilibrium mixture (quadratic in p; vapour pinf = 0)"""
    v = 1 / rho
    eb = e - (1 - Y) * qk[0] - Y * qk[1]
    a = v * ((1 - Y) * cv[0] + Y * cv[1])
    b = v * pinf * ((1 - Y) * cv[0] * g1 + Y * cv[1]) - eb * ((1 - Y) * a_k[0] + Y * a_k[1])
    c = -eb * Y * a_k[1] * pinf
    p = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    T = v / ((1 - Y) * a_k[0] / (p + pinf) + Y * a_k[1] / p)
    return p, T


def e_of(rho, p, Y):
    T = (1 / rho) / ((1 - Y) * a_k[0] / (p + pinf) + Y * a_k[1] / p)
    return (1 - Y) * (cv[0] * T * (p + g1 * pinf) / (p + pinf) + qk[0]) + Y * (cv[1] * T + qk[1])


def Y_eq(rho, e):
    """equilibrium vapour mass fraction at given (rho, e): bisection in ln p on the saturation table"""
    v = 1 / rho
    lo, hi = np.full_like(rho, lpt[0]), np.full_like(rho, lpt[-1])

    def f(lp):
        el, eg = np.interp(lp, lpt, sat["el"]), np.interp(lp, lpt, sat["eg"])
        Y = (e - el) / (eg - el)
        return Y * np.interp(lp, lpt, sat["vg"]) + (1 - Y) * np.interp(lp, lpt, sat["vl"]) - v, Y
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        fm, Y = f(mid)
        up = fm > 0                                    # mixture too light at this pressure -> pressure is higher
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return np.clip(f(0.5 * (lo + hi))[1], 1e-6, 1.0 - 1e-6)


def c_bound(rho, p, T, Y):
    """Wood speed (>= frozen speed c_pT of this model): wave-speed bound for the Rusanov flux"""
    r2 = tp.rho_pT(1, p, T)
    a2 = np.clip(Y * rho / r2, 1e-12, 1 - 1e-12)
    return np.sqrt(1 / (rho * ((1 - a2) / (g1 * (p + pinf)) + a2 / (tp.VAP["gam"] * p))))


def nozzle(theta, pb, x0, ncell=100, tend=0.08, cfl=0.6):
    xf = np.linspace(0, 1, ncell + 1)
    Af = np.where(xf < 0.5, 1 + 3 * ((xf - 0.5) / 0.5) ** 2, 1 + ((xf - 0.5) / 0.5) ** 2)
    Ac = 0.5 * (Af[1:] + Af[:-1])
    dx = 1 / ncell
    r1, r2 = tp.rho_pT(0, p0, T0), tp.rho_pT(1, p0, T0)
    rho_s = 1 / (x0 / r2 + (1 - x0) / r1)
    h_s = x0 * tp.h_pT(1, p0, T0) + (1 - x0) * tp.h_pT(0, p0, T0)
    rho = np.full(ncell, rho_s)
    u = np.zeros(ncell)
    Y = np.full(ncell, x0)
    e = e_of(rho, np.full(ncell, p0), Y)
    t = 0.0
    pb_end = pb
    while t < tend:
        pb = p0 + (pb_end - p0) * min(t / 0.01, 1.0)          # back pressure lowered smoothly during start-up
        p, T = eos_pT(rho, e, Y)
        c = c_bound(rho, p, T, Y)
        dt = cfl * dx / np.max(np.abs(u) + c)
        # ghost cells: inlet = stagnation reservoir (Bernoulli, velocity extrapolated), outlet = back pressure
        ui = max(u[0], 0.0)
        pg = p0 - 0.5 * rho_s * ui * ui
        eg = h_s - 0.5 * ui * ui - pg / rho_s
        if u[-1] < c[-1]:
            po, eo = pb, e_of(rho[-1], pb, Y[-1])
        else:
            po, eo = p[-1], e[-1]
        R = np.concatenate([[rho_s], rho, [rho[-1]]])
        U = np.concatenate([[ui], u, [u[-1]]])
        Pp = np.concatenate([[pg], p, [po]])
        Ee = np.concatenate([[eg], e, [eo]])
        Yy = np.concatenate([[x0], Y, [Y[-1]]])
        Cc = np.concatenate([[c[0]], c, [c[-1]]])
        Q = np.array([R, R * U, R * (Ee + 0.5 * U * U), R * Yy])
        F = np.array([R * U, R * U * U + Pp, U * (R * (Ee + 0.5 * U * U) + Pp), R * U * Yy])
        sm = np.maximum(np.abs(U[:-1]) + Cc[:-1], np.abs(U[1:]) + Cc[1:])
        Fh = 0.5 * (F[:, :-1] + F[:, 1:]) - 0.5 * sm * (Q[:, 1:] - Q[:, :-1])
        q = Q[:, 1:-1] - dt / (Ac * dx) * (Af[1:] * Fh[:, 1:] - Af[:-1] * Fh[:, :-1])
        q[1] += dt / (Ac * dx) * p * (Af[1:] - Af[:-1])
        rho, u = q[0], q[1] / q[0]
        e = q[2] / q[0] - 0.5 * u * u
        Y = np.clip(q[3] / q[0], 1e-6, 1.0 - 1e-6)
        if np.isfinite(theta):
            Ye = Y_eq(rho, e)
            Y = Ye + (Y - Ye) * np.exp(-dt / theta)
        t += dt
    mdot = Af * Fh[0]
    return np.mean(mdot[1:-1]), (mdot.max() - mdot.min()) / np.mean(mdot)


if __name__ == "__main__":
    x0 = 0.1
    Gf, Ge = Gtab[x0][0], Gtab[x0][1]
    res = {}
    for theta, pbs in ((1e-7, (0.97, 0.45, 0.3)), (np.inf, (0.97, 0.45, 0.3)), (3e-4, (0.3,)), (3e-3, (0.3,))):
        for pb in pbs:
            res[(theta, pb)] = nozzle(theta, pb * p0, x0)
            print("   theta=%g pb/p0=%.2f: G_throat=%.1f, non-uniformity %.1e" % (theta, pb, *res[(theta, pb)]))
    unif = max(r[1] for k, r in res.items() if k[1] < 0.9)
    unif_sub = max(r[1] for k, r in res.items() if k[1] > 0.9)
    check("C3 choked runs reached a steady state (mass flow uniform along the nozzle); unchoked runs within 5 %",
          unif < 1e-6 and unif_sub < 0.05, "max non-uniformity: choked %.1e, unchoked %.1e" % (unif, unif_sub))
    for theta, name, Gref in ((1e-7, "theta=1e-7 s (equilibrium limit)", Ge), (np.inf, "frozen composition", Gf)):
        m9, m45, m3 = (res[(theta, pb)][0] for pb in (0.97, 0.45, 0.3))
        check("C3 %s: mass flow rises from p_b/p0=0.97 to 0.45 and is then independent of the back pressure (choked)" % name,
              m9 < 0.97 * m45 and abs(m3 / m45 - 1) < 2e-3, "G_throat = %.0f, %.0f, %.0f kg/m2s" % (m9, m45, m3))
        check("C3 %s: choked mass flux equals the isentropic critical value of C1 within the first-order discretisation error" % name,
              abs(m3 / Gref - 1) < 0.03, "resolved %.0f vs. %.0f (%+.2f %%)" % (m3, Gref, 100 * (m3 / Gref - 1)))
    ex = []
    for theta, Gref in ((1e-7, Ge), (np.inf, Gf)):
        G200 = nozzle(theta, 0.3 * p0, x0, ncell=200)[0]
        G100 = res[(theta, 0.3)][0]
        ex.append((G100 / Gref - 1, G200 / Gref - 1, (2 * G200 - G100) / Gref - 1))
    check("C3 mesh refinement 100 -> 200 cells: first-order convergence towards the isentropic critical values (Richardson within 0.5 %)",
          all(0.4 < e[1] / e[0] < 0.65 and abs(e[2]) < 5e-3 for e in ex),
          "HEM: %+.2f %%, %+.2f %%, extrapolated %+.2f %%; frozen: %+.2f %%, %+.2f %%, extrapolated %+.2f %%" % tuple(100 * v for e in ex for v in e))
    seq = [res[(th, 0.3)][0] for th in (1e-7, 3e-4, 3e-3, np.inf)]
    check("C3 choked mass flux increases monotonically with the relaxation time, from the HEM to the frozen value",
          all(seq[i] < seq[i + 1] for i in range(3)), "theta = 1e-7, 3e-4, 3e-3, inf: G = " + ", ".join("%.0f" % s for s in seq) + " kg/m2s")
    finish()
