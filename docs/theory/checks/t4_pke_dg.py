#!/usr/bin/env python3
"""T4 check 2: point kinetics solved by upwind time-DG (Python reference of the slab solve).

  (1) inhour equation: roots of  rho = Lam w + sum beta_i w/(w+lam_i)  == eigenvalues of the PKE matrix;
  (2) step reactivity vs matrix-exponential reference (mpmath, 40 digits): slab-end order 2N+1;
  (3) ramp reactivity vs Radau reference (scipy, rtol 1e-13);
  (4) prompt-jump limit Lam -> 0: DG solution of the stiff ODE converges to the DG solution of the
      index-1 DAE (n-row multiplied by Lam) at rate O(Lam); jump value n0*beta/(beta-rho);
  (5) nonlinear feedback (adiabatic fuel temperature): order of three quadrature variants
      ('radau', 'gauss' with M = N+1, 'cgl' = interpolate-at-CGL-then-integrate);
  (6) stiff regime Lam << h*beta: order of the slaved (prompt) variable n for the three variants.
Illustrative six-group data (Keepin-type U-235 thermal set) -- test data only.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mpmath as mp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from t4_lib import *

ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")


def pke_matrix(rho, Lam):
    G = len(BETA_I)
    A = np.zeros((G + 1, G + 1))
    A[0, 0] = (rho - BETA) / Lam
    A[0, 1:] = LAM_I / Lam
    A[1:, 0] = BETA_I
    A[1:, 1:] = -np.diag(LAM_I)
    return A


# ---------------------------------------------------------------- (1) inhour
Lam = 2e-5
for rho in (0.003, -0.01, 0.5 * BETA):
    ev = np.linalg.eigvals(pke_matrix(rho, Lam))
    ev = np.sort(ev.real)
    F = lambda w: Lam * w + np.sum(BETA_I * w / (w + LAM_I)) - rho
    # dominant root lies above -min(lam) when rho>0 ; check eigenvalue satisfies the inhour relation
    res = max(abs(F(w)) for w in ev)
    report(f"inhour residual of PKE eigenvalues (rho={rho:+.4f})", res < 1e-9, f"(max {res:.1e})")

# ---------------------------------------------------------------- (2) step reactivity
mp.mp.dps = 40


def step_exact(rho, T, Lam):
    A = mp.matrix(pke_matrix(rho, Lam).tolist())
    u0 = mp.matrix(list(pke_equilibrium()))
    return np.array([float(x) for x in mp.expm(A * T) * u0])


def order_from_window(hs, errs, lo=3e-12, hi=1e-5):
    pairs = [(hs[i], hs[i + 1], errs[i], errs[i + 1]) for i in range(len(hs) - 1)
             if lo < errs[i + 1] and errs[i] < hi and errs[i] > errs[i + 1]]
    if not pairs:
        return None
    # the last valid pair is the most asymptotic one
    h0, h1, e0, e1 = pairs[-1]
    return np.log(e0 / e1) / np.log(h0 / h1)


for rho, T in ((0.003, 0.1), (0.0075, 0.03)):
    ref = step_exact(rho, T, Lam)
    f = pke_rhs_factory(Lam, lambda t, u, r=rho: r)
    for N in (1, 2, 3):
        hs, er = [], []
        for k in range(0, 9):
            tg = np.linspace(0, T, 2 ** k + 1)
            ends, _ = SlabDG(N, "radau").march(f, pke_equilibrium(), tg)
            hs.append(T / 2 ** k)
            er.append(abs(ends[-1][0] - ref[0]) / ref[0])
        p = order_from_window(hs, er)
        report(f"step rho={rho:+.4f}, N={N}: slab-end order ~ {2*N+1}", p is not None and p > 2 * N + 1 - 0.4,
               f"(observed {p if p is None else round(p, 2)})")

# ---------------------------------------------------------------- (3) ramp reactivity
rho_r = 0.004  # per second
T = 0.8
fr = pke_rhs_factory(Lam, lambda t, u: rho_r * t)
sol = solve_ivp(lambda t, u: fr(t, u).real, [0, T], pke_equilibrium(), method="Radau", rtol=1e-13, atol=1e-18)
ref = sol.y[:, -1]
for var in ("gauss",):
    for N in (1, 2, 3):
        hs, er = [], []
        for k in range(1, 10):
            tg = np.linspace(0, T, 2 ** k + 1)
            ends, _ = SlabDG(N, var, M=N + 1).march(fr, pke_equilibrium(), tg)
            hs.append(T / 2 ** k)
            er.append(abs(ends[-1][0] - ref[0]) / ref[0])
        p = order_from_window(hs, er, lo=5e-12, hi=1e-4)
        report(f"ramp {rho_r}/s, N={N} ({var}, M=N+1): order ~ {2*N+1}", p is not None and p > 2 * N + 1 - 0.8,
               f"(observed {p if p is None else round(p, 2)})")

# ---------------------------------------------------------------- (4) prompt-jump limit
rho = 0.5 * BETA
h = 1e-3
N = 2
u0 = pke_equilibrium()


def dg_scaled(Lam_, N, h, nsl=1, variant="radau"):
    fs = lambda t, u: np.concatenate([[(rho - BETA) * u[0] + np.sum(LAM_I * u[1:])],
                                      BETA_I * u[0] - LAM_I * u[1:]])
    E = np.concatenate([[Lam_], np.ones(6)])
    s = SlabDG(N, variant)
    tg = np.linspace(0, h, nsl + 1)
    ends, slabs = s.march(fs, u0, tg, E=E)
    return ends[-1], slabs[0], s


ref0, slab0, s0 = dg_scaled(0.0, N, h)
errs = []
Lams = [1e-7, 1e-8, 1e-9, 1e-10, 1e-11]
for L in Lams:
    e, _, _ = dg_scaled(L, N, h)
    errs.append(abs(e[0] - ref0[0]) / ref0[0])
print("   Lam ->0:  |n_DG(Lam)-n_DG(0)|/n =", ["%.2e" % x for x in errs])
rates = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
report("DG(2) solution converges to the DAE-DG solution as Lam->0 at rate O(Lam)",
       all(abs(r - 10) < 1.5 for r in rates[-3:]), f"(ratios {['%.2f' % r for r in rates]})")
dn = u0[0] * BETA / (BETA - rho) - u0[0]   # prompt-jump amplitude n(0+) - n(0-)
pred = (N + 1) * Lams[-1] * dn / (h * (BETA - rho)) / ref0[0]
report("leading prompt-layer error of DG(N): (N+1) Lam dn / (h (beta-rho) n_end) (from zR(z) -> (-1)^(N+1)(N+1))",
       abs(errs[-1] / pred - 1) < 0.1, f"(measured {errs[-1]:.3e}, predicted {pred:.3e})")
# value of n at start of slab for DAE limit vs prompt jump formula, tiny slab
ref_s, slab_s, s_s = dg_scaled(0.0, N, 1e-6)
n_plus = s_s.evaluate(slab_s, 0.0)[0, 0]
jump = u0[0] * BETA / (BETA - rho)
report("prompt jump: n(0+)/n0 = beta/(beta-rho) for the DAE limit (tiny slab)", abs(n_plus / jump - 1) < 1e-5,
       f"(DG {n_plus:.6f}, formula {jump:.6f})")
# finite Lam, slab >> prompt time constant: compare with exact solution
for Lam_f in (1e-8, 1e-10, 1e-12):
    ex = step_exact(rho, 1e-3, Lam_f)
    e, _, _ = dg_scaled(Lam_f, 1, 1e-3)
    zf = -1e-3 * (BETA - rho) / Lam_f
    report(f"L-stable: one slab, h(beta-rho)/Lam={-zf:.0e}, N=1 stays within 3|R_(1,2)(z)| ~ 6/|z| of exact",
           abs(e[0] / ex[0] - 1) < max(6 / abs(zf), 1e-9) + 1e-9, f"(rel err {abs(e[0] / ex[0] - 1):.2e})")

# ---------------------------------------------------------------- (5) nonlinear feedback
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
sol = solve_ivp(lambda t, u: fnl(t, u).real, [0, T], u0n, method="Radau", rtol=1e-13, atol=1e-16)
ref = sol.y[:, -1]
orders = {}
for var, M in (("radau", None), ("gauss", "N+1"), ("cgl", None)):
    for N in (1, 2, 3):
        hs, er = [], []
        for k in range(1, 9):
            tg = np.linspace(0, T, 2 ** k + 1)
            s = SlabDG(N, var, M=(N + 1 if M else None))
            ends, _ = s.march(fnl, u0n, tg)
            hs.append(T / 2 ** k)
            er.append(abs(ends[-1][0] - ref[0]) / ref[0])
        orders[(var, N)] = order_from_window(hs, er, lo=3e-12, hi=1e-5)
        print(f"   feedback test  variant={var:5s} N={N}: observed slab-end order {orders[(var, N)]}")
for var in ("radau", "gauss"):
    for N in (1, 2, 3):
        p = orders[(var, N)]
        report(f"feedback, {var}, N={N}: order ~ {2*N+1}", p is not None and p > 2 * N + 1 - 0.8, f"(observed {p:.2f})")
for N in (4, 5):
    hs, er = [], []
    for k in range(1, 9):
        tg = np.linspace(0, T, 2 ** k + 1)
        ends, _ = SlabDG(N, "cgl").march(fnl, u0n, tg)
        hs.append(T / 2 ** k)
        er.append(abs(ends[-1][0] - ref[0]) / ref[0])
    orders[("cgl", N)] = order_from_window(hs, er, lo=3e-12, hi=1e-5)
    print(f"   feedback test  variant=cgl   N={N}: observed slab-end order {orders[('cgl', N)]}")
for N in (1, 2, 3, 4, 5):
    p = orders[("cgl", N)]
    pred = 2 * (N // 2) + 2
    report(f"feedback, cgl-interpolated, N={N}: observed order {pred} = 2*floor(N/2)+2 (< 2N+1 for N>=2)",
           p is not None and abs(p - pred) < 0.35, f"(observed {p:.2f})")

# ---------------------------------------------------------------- (6) stiff regime (Lam << h*beta): algebraic variable n
Lam_s = 1e-9
rho_r = 0.004
T = 0.8
fs_ = lambda t, u: np.concatenate([[(rho_r * t - BETA) * u[0] + np.sum(LAM_I * u[1:])], BETA_I * u[0] - LAM_I * u[1:]])
E_s = np.concatenate([[Lam_s], np.ones(6)])
fr_ = pke_rhs_factory(Lam_s, lambda t, u: rho_r * t)
sol = solve_ivp(lambda t, u: fr_(t, u).real, [0, T], pke_equilibrium(), method="Radau", rtol=1e-13, atol=1e-20)
ref = sol.y[:, -1]
stiff = {}
for var in ("radau", "gauss", "cgl"):
    for N in (1, 2, 3):
        hs, er = [], []
        for k in range(1, 10):
            tg = np.linspace(0, T, 2 ** k + 1)
            sv = SlabDG(N, var, M=N + 1)
            ends, _ = sv.march(fs_, pke_equilibrium(), tg, E=E_s)
            hs.append(T / 2 ** k)
            er.append(abs(ends[-1][0] - ref[0]) / ref[0])
        stiff[(var, N)] = order_from_window(hs, er, lo=3e-12, hi=1e-3)
        print(f"   stiff regime (Lam=1e-9) ramp, variant={var:5s} N={N}: order of n at slab end {stiff[(var, N)]}")
for N, thr in ((1, 2.2), (2, 4.2), (3, 5.5)):
    report(f"stiff regime, right-Radau (== Radau IIA), N={N}: n converges at order ~ 2N+1", stiff[("radau", N)] > thr,
           f"(observed {stiff[('radau', N)]:.2f})")
for N in (1, 2, 3):
    report(f"stiff regime, Galerkin/Gauss-point enforcement, N={N}: algebraic variable only order N+1",
           abs(stiff[("gauss", N)] - (N + 1)) < 0.35, f"(observed {stiff[('gauss', N)]:.2f})")

# ---------------------------------------------------------------- (7) real poles of R: singular slab matrix
Lam = 2e-5
rho = 0.003
A = pke_matrix(rho, Lam)
w0 = np.max(np.linalg.eigvals(A).real)
fl = lambda t, u: A @ u


def jac_cond(N, h):
    sv = SlabDG(N, "radau")
    U = np.tile(pke_equilibrium(), (N + 1, 1))
    n = U.size
    J = np.zeros((n, n))
    for k in range(n):
        Uc = U.astype(complex)
        Uc.flat[k] += 1e-30j
        J[:, k] = sv.residual(Uc, 0, h, fl, pke_equilibrium()).ravel().imag / 1e-30
    return np.linalg.cond(J)


for N, pole in ((0, 1.0), (2, 3.6378), (4, 6.2867)):
    c_pole, c_off = jac_cond(N, pole / w0), jac_cond(N, 0.8 * pole / w0)
    report(f"N={N}: slab Jacobian is (nearly) singular when h*omega_0 = {pole} (real pole of R)", c_pole > 1e3 * c_off,
           f"(cond {c_pole:.1e} vs {c_off:.1e}; omega_0={w0:.4f}/s)")
c1p, c1o = jac_cond(1, 3.0 / w0), jac_cond(1, 2.4 / w0)
report("N=1: no real pole, no singular step size", c1p < 10 * c1o, f"(cond {c1p:.1e} vs {c1o:.1e})")

sys.exit(0 if ok_all else 1)
