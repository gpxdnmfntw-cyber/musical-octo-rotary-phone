#!/usr/bin/env python3
"""T4 check 6: exact Galerkin (variant E, #29 design) for the kinetics block.

  (1) non-stiff nonlinear feedback: slab-end order 2N+1 for exact Galerkin;
  (2) stiff limit (Lam = 1e-9 s) ramp: slab-end n(t_{n+1}) only N+1, but d_1 and the *recovered* n keep 2N+1;
  (3) stiff limit with fuel-temperature feedback: theta and recovered n keep 2N+1;
  (4) non-polynomial feedback (Doppler ~ sqrt) by padded interpolation at M nodes of several families,
      then exact product and projection: orders;
  (5) defect coefficients: int omega for CGL / Gauss / Radau node polynomials (ingredients of Prop. 5.5).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from numpy.polynomial import legendre as npleg
from scipy.integrate import solve_ivp
from t4_lib import *

ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")


def window_order(hs, errs, lo=3e-12, hi=1e-4):
    pairs = [(hs[i], hs[i + 1], errs[i], errs[i + 1]) for i in range(len(hs) - 1)
             if lo < errs[i + 1] and errs[i] < hi and errs[i] > errs[i + 1]]
    if not pairs:
        return None
    h0, h1, e0, e1 = pairs[-1]
    return np.log(e0 / e1) / np.log(h0 / h1)


# ------------------------------------------------------------------ (1) non-stiff nonlinear feedback
Lam = 2e-5
rho0, alpha, a, b = 0.0045, 2e-4, 20.0, 0.5


def fnl(t, u):
    n, d, th = u[0], u[1:7], u[7]
    out = np.empty_like(u)
    out[0] = ((rho0 - alpha * th - BETA) * n + np.sum(LAM_I * d)) / Lam
    out[1:7] = BETA_I * n - LAM_I * d
    out[7] = a * n - b * th
    return out


u0n = np.concatenate([pke_equilibrium(), [0.0]])
T = 0.2
ref = solve_ivp(lambda t, u: fnl(t, u).real, [0, T], u0n, method="Radau", rtol=1e-13, atol=1e-16).y[:, -1]
for N in (1, 2, 3):
    hs, er = [], []
    for k in range(1, 9):
        ends, _ = SlabDG(N, "exact").march(fnl, u0n, np.linspace(0, T, 2 ** k + 1))
        hs.append(T / 2 ** k); er.append(abs(ends[-1][0] - ref[0]) / ref[0])
    p = window_order(hs, er)
    report(f"exact Galerkin, nonlinear feedback (non-stiff), N={N}: order 2N+1", p is not None and p > 2 * N + 1 - 0.7, f"(observed {p:.2f})")

# ------------------------------------------------------------------ (2) stiff ramp, recovery of n
Lam_s = 1e-9
rho_r = 0.004
T = 0.8
fs_ = lambda t, u: np.concatenate([[(rho_r * t - BETA) * u[0] + np.sum(LAM_I * u[1:])], BETA_I * u[0] - LAM_I * u[1:]])
E_s = np.concatenate([[Lam_s], np.ones(6)])
fr_ = pke_rhs_factory(Lam_s, lambda t, u: rho_r * t)
ref = solve_ivp(lambda t, u: fr_(t, u).real, [0, T], pke_equilibrium(), method="Radau", rtol=1e-13, atol=1e-20).y[:, -1]


def recovered_n(uend, rho_end, rho_t, Lam_, q=0.0):
    """n(t_{n+1}) from the differential variables only.
    Exact relation: (beta-rho) n = sum lam_i d_i + Lam q - Lam n'.  Eliminating n' with the differentiated relation
    n' = [sum lam_i (beta_i n - lam_i d_i) + n rho_t]/(beta-rho) (first order in Lam) gives a linear equation for n."""
    d = uend[1:7]
    S1 = np.sum(LAM_I * BETA_I)
    S2 = np.sum(LAM_I ** 2 * d)
    br = BETA - rho_end
    return (np.sum(LAM_I * d) + Lam_ * q + Lam_ * S2 / br) / (br + Lam_ * (S1 + rho_t) / br)


res = {}
for N in (1, 2, 3):
    hs, e_n, e_d, e_r = [], [], [], []
    for k in range(1, 10):
        ns = 2 ** k
        tg = np.linspace(0, T, ns + 1)
        sv = SlabDG(N, "exact")
        ends, slabs = sv.march(fs_, pke_equilibrium(), tg, E=E_s)
        hh = T / ns
        ue = sv.evaluate(slabs[-1], 1.0)[0]
        nr = recovered_n(ue, rho_r * T, rho_r, Lam_s)
        hs.append(hh)
        e_n.append(abs(ends[-1][0] - ref[0]) / ref[0])
        e_d.append(abs(ends[-1][1] - ref[1]) / ref[1])
        e_r.append(abs(nr - ref[0]) / ref[0])
    res[N] = (window_order(hs, e_n, lo=1e-9, hi=1e-3), window_order(hs, e_d, lo=1e-9, hi=1e-3), window_order(hs, e_r, lo=1e-9, hi=1e-3))
    print(f"   stiff ramp, exact Galerkin N={N}: orders of n(t_n+1), d_1, recovered n: {res[N]}")
for N in (1, 2, 3):
    pn, pd, pr = res[N]
    report(f"stiff ramp, exact Galerkin N={N}: unrecovered n(t_n+1) only order N+1", abs(pn - (N + 1)) < 0.4, f"({pn:.2f})")
    report(f"stiff ramp, exact Galerkin N={N}: d_1 and recovered n reach ~2N+1 (None = below round-off)",
           all(p is None or p > 2 * N + 1 - 1.0 for p in (pd, pr)), f"(d_1 {pd}, recovered n {pr}; None = not measured, below round-off)")

# ------------------------------------------------------------------ (2b) realistic Lam: default output u(1-) vs recovery
def recovery_criterion(uend, rho_end, rho_t, Lam_, h, eps_out, z_min=10.0):
    """Stated, checkable criterion for using the recovery (5.3) instead of the slab-end value u(1-):
    (i) rho < beta; (ii) stiff prompt mode z = h(beta-rho)/Lam >= z_min; (iii) estimated floor kappa^2 <= eps_out, where
    kappa = |n_rec - n_rec0|/n_rec is the size of the first-order Lam correction and n_rec0 = sum lam d/(beta-rho).
    (The slab must also lie outside the prompt layer: t_{n+1}-t_jump >= 5 Lam/(beta-rho); not tested here.)"""
    if rho_end >= BETA:
        return False, None
    z = h * (BETA - rho_end) / Lam_
    n0 = np.sum(LAM_I * uend[1:7]) / (BETA - rho_end)
    nr = recovered_n(uend, rho_end, rho_t, Lam_)
    kappa = abs(nr - n0) / abs(nr)
    return (z >= z_min and kappa ** 2 <= eps_out), kappa


Lam_r = 2e-5
E_r = np.concatenate([[Lam_r], np.ones(6)])
fr2_ = pke_rhs_factory(Lam_r, lambda t, u: rho_r * t)
ref_r = solve_ivp(lambda t, u: fr2_(t, u).real, [0, T], pke_equilibrium(), method="Radau", rtol=1e-13, atol=1e-20).y[:, -1]
fsr_ = lambda t, u: np.concatenate([[((rho_r * t - BETA) * u[0] + np.sum(LAM_I * u[1:])) ], BETA_I * u[0] - LAM_I * u[1:]])
print("   Lam = 2e-5 s ramp (T=0.8): relative error of n(T): slab-end u(1-)  |  recovery (5.3)  | criterion(eps_out=1e-6) kappa")
floor_ok = True
for N in (1, 2, 3):
    rows = []
    for ns in (4, 8, 16, 32, 64):
        tg = np.linspace(0, T, ns + 1)
        sv = SlabDG(N, "exact")
        ends, slabs = sv.march(fsr_, pke_equilibrium(), tg, E=E_r)
        ue = sv.evaluate(slabs[-1], 1.0)[0]
        nrec = recovered_n(ue, rho_r * T, rho_r, Lam_r)
        use, kap = recovery_criterion(ue, rho_r * T, rho_r, Lam_r, T / ns, 1e-6)
        rows.append((ns, abs(ends[-1][0] - ref_r[0]) / ref_r[0], abs(nrec - ref_r[0]) / ref_r[0], use, kap))
    print(f"   N={N}: " + "; ".join(f"{r[0]} slabs: {r[1]:.1e} | {r[2]:.1e} | use={r[3]}, kappa={r[4]:.1e}" for r in rows))
    # the recovery error saturates at an h-independent floor (does not decrease with h), the slab-end value does
    floor_ok &= rows[-1][2] > 1e-5 and rows[-1][1] < rows[0][1] / 10 and rows[-1][1] < rows[-1][2]
    floor_ok &= not any(r[3] for r in rows)
report("Lam=2e-5: recovery (5.3) has an h-independent floor; u(1-) converges below it; criterion never selects recovery at eps_out=1e-6", floor_ok)
# in the stiff limit Lam=1e-9 the criterion selects recovery (kappa^2 << eps_out) on the coarse slabs
sv = SlabDG(2, "exact")
tg = np.linspace(0, T, 9)
ends, slabs = sv.march(fs_, pke_equilibrium(), tg, E=E_s)
use, kap = recovery_criterion(sv.evaluate(slabs[-1], 1.0)[0], rho_r * T, rho_r, Lam_s, T / 8, 1e-6)
report("Lam=1e-9 (stiff limit): criterion selects recovery", use, f"(kappa={kap:.1e})")

# ------------------------------------------------------------------ (3) stiff with temperature feedback
rho0f, alf, af, bf = 0.002, 2e-4, 20.0, 0.5
T = 1.0


def fsf(t, u):
    n, d, th = u[0], u[1:7], u[7]
    return np.concatenate([[(rho0f - alf * th - BETA) * n + np.sum(LAM_I * d)], BETA_I * n - LAM_I * d, [af * n - bf * th]])


E_f = np.concatenate([[Lam_s], np.ones(7)])
fref = lambda t, u: np.concatenate([[((rho0f - alf * u[7] - BETA) * u[0] + np.sum(LAM_I * u[1:7])) / Lam_s],
                                    BETA_I * u[0] - LAM_I * u[1:7], [af * u[0] - bf * u[7]]])
u0f = np.concatenate([pke_equilibrium(), [0.0]])
ref = solve_ivp(lambda t, u: fref(t, u).real, [0, T], u0f, method="Radau", rtol=1e-13, atol=1e-20).y[:, -1]
for N in (1, 2):
    hs, e_th, e_r, e_n = [], [], [], []
    for k in range(1, 9):
        ns = 2 ** k
        sv = SlabDG(N, "exact")
        ends, slabs = sv.march(fsf, u0f, np.linspace(0, T, ns + 1), E=E_f)
        hh = T / ns
        uend = sv.evaluate(slabs[-1], 1.0)[0]
        npr = sv.end_derivative(slabs[-1], hh)[0]
        rho_e = rho0f - alf * uend[7]
        n0 = np.sum(LAM_I * uend[1:7]) / (BETA - rho_e)
        nr = recovered_n(uend[:7], rho_e, -alf * (af * n0 - bf * uend[7]), Lam_s)
        hs.append(hh); e_th.append(abs(uend[7] - ref[7]) / ref[7]); e_r.append(abs(nr - ref[0]) / ref[0]); e_n.append(abs(uend[0] - ref[0]) / ref[0])
    p_th, p_r, p_n = (window_order(hs, e, lo=1e-9, hi=1e-3) for e in (e_th, e_r, e_n))
    print(f"   stiff + feedback, N={N}: theta {p_th:.2f}, recovered n {p_r:.2f}, unrecovered n {p_n:.2f}")
    report(f"stiff + feedback, exact Galerkin N={N}: theta and recovered n ~2N+1, unrecovered n ~N+1",
           p_th > 2 * N + 1 - 0.8 and p_r > 2 * N + 1 - 0.8 and abs(p_n - (N + 1)) < 0.5)

# ------------------------------------------------------------------ (4) non-polynomial (sqrt Doppler) feedback
aD = 2e-4
g_np = lambda t, u: -aD * (np.sqrt(u[7] + 1.0) - 1.0)


def fpad(t, u, R=None):
    n, d, th = u[0], u[1:7], u[7]
    if R is None:
        R = g_np(t, u)
    out = np.empty_like(u)
    out[0] = ((rho0 + R - BETA) * n + np.sum(LAM_I * d)) / Lam
    out[1:7] = BETA_I * n - LAM_I * d
    out[7] = a * n - b * th
    return out


T = 0.2
ref = solve_ivp(lambda t, u: fpad(t, u.real).real, [0, T], u0n, method="Radau", rtol=1e-13, atol=1e-16).y[:, -1]
pad_orders = {}
for kind, Mf, lab in (("none", None, "exact"), ("cgl", lambda N: N + 1, "CGL N+1"), ("gauss", lambda N: N + 1, "Gauss N+1"),
                      ("radau", lambda N: N + 1, "Radau N+1"), ("cgl", lambda N: 2 * N + 1, "CGL 2N+1")):
    for N in (1, 2, 3):
        hs, er = [], []
        for k in range(1, 9):
            sv = SlabDG(N, "exact")
            if kind != "none":
                sv.nonpoly = (g_np, pad_nodes(kind, Mf(N)))
            ends, _ = sv.march(fpad, u0n, np.linspace(0, T, 2 ** k + 1))
            hs.append(T / 2 ** k); er.append(abs(ends[-1][0] - ref[0]) / ref[0])
        pad_orders[(lab, N)] = window_order(hs, er, hi=1e-5)
    print(f"   sqrt Doppler, padding {lab:10s}: orders N=1,2,3 -> " + ", ".join(f"{pad_orders[(lab, N)]:.2f}" for N in (1, 2, 3)))
for lab in ("exact", "Gauss N+1", "Radau N+1", "CGL 2N+1"):
    report(f"padded interpolation '{lab}': order 2N+1 for N=1,2,3",
           all(pad_orders[(lab, N)] > 2 * N + 1 - 0.8 for N in (1, 2, 3)), "(" + ", ".join(f"{pad_orders[(lab, N)]:.2f}" for N in (1, 2, 3)) + ")")
report("padded interpolation 'CGL N+1': order capped at 2*floor(N/2)+2 (N=1,2,3)",
       all(abs(pad_orders[("CGL N+1", N)] - (2 * (N // 2) + 2)) < 0.35 for N in (1, 2, 3)),
       "(" + ", ".join(f"{pad_orders[('CGL N+1', N)]:.2f}" for N in (1, 2, 3)) + ")")

# ------------------------------------------------------------------ (5) defect coefficients
print("\n   int_0^1 omega(s) s^k ds for the node polynomial omega = prod (s - s_j), N+1 nodes:")
def moments(nodes, kmax=2):
    om = np.poly1d(np.poly(nodes))
    return [np.polyint(om * np.poly1d([1] + [0] * k))(1) - np.polyint(om * np.poly1d([1] + [0] * k))(0) for k in range(kmax + 1)]


okc = True
for N in range(1, 9):
    mc = moments(cgl_nodes(N))
    mg = moments(gauss_rule(N + 1)[0], N + 1)       # Gauss: omega orth to P_N (moments k<=N vanish)
    mr = moments(radau_nodes(N), N)                # right Radau: omega orth to P_{N-1}
    odd = N % 2 == 1
    okc &= (abs(mc[0]) > 1e-10) == odd
    okc &= all(abs(x) < 1e-12 for x in mg[: N + 1])
    okc &= all(abs(x) < 1e-12 for x in mr[: N])
    print(f"   N={N}: CGL int omega = {mc[0]: .3e}, int omega (s-1/2) = {mc[1] - 0.5 * mc[0]: .3e}")
report("CGL: int omega != 0 iff N odd; Gauss: omega orth P_N; Radau: omega orth P_{N-1}  (N=1..8)", okc)
okeven = all(abs(moments(cgl_nodes(N))[1] - 0.5 * moments(cgl_nodes(N))[0]) > 1e-8 for N in range(2, 9, 2))
report("even N: first nonvanishing moment int omega (s-1/2) != 0 (so order N+2, not higher)", okeven)

sys.exit(0 if ok_all else 1)
