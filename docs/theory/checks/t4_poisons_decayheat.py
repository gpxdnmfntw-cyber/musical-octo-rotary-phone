#!/usr/bin/env python3
"""T4 check 3: poisons (I/Xe, Pm/Sm), decay-heat exponential-sum structure, coupled stiff run.

  (1) equilibrium Xe worth and saturation value -(gamma_I+gamma_X)/nu;
  (2) Xe/I after shutdown: DG(N) on geometric slabs vs closed form; peak time formula; peak exists iff
      gamma_I*Phi > lambda_X*gamma_X;   Pm/Sm after shutdown;
  (3) decay heat H_j' = alpha_j F - lambda_j H_j: DG vs closed form (operate T0 then shut down), exponential
      sum obtained by NNLS fit of an *illustrative* power-law pulse response (interface check for the
      'DCD-matching' option); Bateman chain (U-239 -> Np-239 structure);
  (4) coupled PKE + fuel temperature + I/Xe closed loop, stiffness ratio ~1e8, vs Radau reference.
All nuclear data below are ILLUSTRATIVE textbook-level numbers for testing only; [to verify] before any use.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import nnls
from t4_lib import *

ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")


# ILLUSTRATIVE data (thermal U-235, textbook values; to verify against ENDF/B before use)
nu = 2.43
gI, gX = 0.0639, 0.00237            # cumulative I-135 yield, direct Xe-135 yield
lI, lX = np.log(2) / (6.57 * 3600), np.log(2) / (9.14 * 3600)
sigX = 2.6e-18                       # cm^2 (about 2.6e6 b)
phi0 = 3.0e13                        # n/cm^2/s nominal flux
Phi = sigX * phi0                    # Xe burn-up rate at nominal flux [1/s]

# ---------------------------------------------------------------- (1) equilibrium
chi_eq = (gI + gX) / nu * Phi / (lX + Phi)
print(f"   Phi = {Phi:.3e} 1/s ; equilibrium Xe worth = {-chi_eq*1e5:.0f} pcm ; saturation = {-(gI+gX)/nu*1e5:.0f} pcm")
chi_big = (gI + gX) / nu * (1e4 * Phi) / (lX + 1e4 * Phi)
report("Xe equilibrium worth -> -(gI+gX)/nu as flux -> infinity", abs(chi_big - (gI + gX) / nu) < 1e-4 * (gI + gX) / nu)
iota_eq = gI / nu * Phi / lI
f_xe = lambda t, u, n=1.0: np.array([gI / nu * Phi * n - lI * u[0],
                                      gX / nu * Phi * n + lI * u[0] - (lX + Phi * n) * u[1]])
res = np.max(np.abs(f_xe(0, np.array([iota_eq, chi_eq]))))
report("equilibrium (iota,chi) is a fixed point of the poison ODE", res < 1e-14, f"(res {res:.1e})")

# ---------------------------------------------------------------- (2) shutdown transients
I0, X0 = iota_eq, chi_eq
C = lI * I0 / (lX - lI)


def xe_exact(t):
    return X0 * np.exp(-lX * t) + (lI * I0 / (lI - lX)) * (np.exp(-lX * t) - np.exp(-lI * t))


tstar = np.log(lI * C / (lX * (C - X0))) / (lI - lX)
peak_exists = gI * Phi > lX * gX
tt = np.linspace(0, 80 * 3600, 400001)
tnum = tt[np.argmax(xe_exact(tt))]
report("Xe peak time formula t* = ln[lI C/(lX (C-X0))]/(lI-lX)", abs(tnum - tstar) < 2.0 and peak_exists,
       f"(t*={tstar/3600:.3f} h, numeric {tnum/3600:.3f} h, peak/X0={xe_exact(tstar)/X0:.3f})")
report("peak exists iff gamma_I*Phi > lambda_X*gamma_X", peak_exists == (xe_exact(tstar) > X0 * (1 + 1e-12)))

f_sd = lambda t, u: np.array([-lI * u[0], lI * u[0] - lX * u[1]])
# geometric slabs from 1 s to 100 h
def geom(t1, T, ns):
    return np.concatenate([[0.0], np.geomspace(t1, T, ns)])


Tend = 100 * 3600.0
for N in (1, 2, 3):
    hsn, er = [], []
    for ns in (12, 24, 48, 96):
        tg = geom(1.0, Tend, ns)
        ends, _ = SlabDG(N, "gauss", M=N + 1).march(f_sd, np.array([I0, X0]), tg)
        e = max(abs(ends[k, 1] - xe_exact(tg[k])) for k in range(len(tg))) / X0
        er.append(e); hsn.append(ns)
    # geometric ratio r = (T/t1)^(1/ns) -> max step h ~ T ln(r)/... ; test convergence rate in 1/ns
    p = np.log(er[-2] / er[-1]) / np.log(2.0)
    report(f"Xe/I after shutdown: DG({N}) on geometric slabs, max slab-end error", p > 2 * N + 1 - 0.8 and er[-1] < er[0],
           f"(errors {['%.1e' % x for x in er]}, rate in #slabs {p:.1f})")

# Pm/Sm: S' = lP*P, P'=-lP*P (shutdown, no burn): S(t)=S0+P0(1-exp(-lP t))
lP = np.log(2) / (53.1 * 3600)
P0, S0 = 0.012, 0.020
f_pm = lambda t, u: np.array([-lP * u[0], lP * u[0]])
tg = geom(1.0, 4000 * 3600.0, 30)
ends, _ = SlabDG(2, "gauss", M=3).march(f_pm, np.array([P0, S0]), tg)
exS = S0 + P0 * (1 - np.exp(-lP * tg))
report("Pm/Sm after shutdown: DG(2) reaches S0+P0 (asymptote) and matches closed form",
       np.max(np.abs(ends[:, 1] - exS)) < 5e-6 and abs(ends[-1, 1] - (S0 + P0)) < 1e-4 * P0,
       f"(max err {np.max(np.abs(ends[:, 1] - exS)):.1e})")

# ---------------------------------------------------------------- (3) decay heat
# illustrative pulse response g(s) = 0.0622*0.2*s^-1.2 [1/s per unit power], from a simple public power-law
# (Way-Wigner-type) approximation  P/P0 = 0.0622 [t^-0.2 - (t+T)^-0.2]; NOT the ANS-5.1 data.
lam_grid = np.logspace(-9, 1, 31)
s_pts = np.logspace(0, 8, 400)
g = lambda s: 0.0622 * 0.2 * s ** -1.2
Amat = np.exp(-np.outer(s_pts, lam_grid)) / g(s_pts)[:, None]  # relative weighting
cn = np.linalg.norm(Amat, axis=0)
alpha, _ = nnls(Amat / cn, np.ones_like(s_pts), maxiter=20000)
alpha = alpha / cn
fit = np.exp(-np.outer(s_pts, lam_grid)) @ alpha
relerr = np.max(np.abs(fit / g(s_pts) - 1))
report("NNLS exponential-sum fit of a tabulated pulse response (DCD-matching interface), 1 s..1e8 s", relerr < 0.06,
       f"({np.count_nonzero(alpha)} active groups of {len(lam_grid)}, max rel err {relerr:.2e})")
keep = alpha > 0
al, la = alpha[keep], lam_grid[keep]
T0 = 3 * 365 * 86400.0       # operate at F=1 for three years then shut down
f_dh = lambda t, H: al - la * H
H0 = np.zeros(len(al))


def dh_exact(t):          # t >= T0
    return (al / la) * (1 - np.exp(-la * T0)) * np.exp(-la * (t - T0))


def run_dh(nop, noff, N=2):
    s = SlabDG(N, "gauss", M=N + 1)
    tg_op = np.concatenate([[0.0], np.geomspace(1.0, T0, nop)])
    ends, _ = s.march(f_dh, H0, tg_op)
    Hs = ends[-1]
    tg_off = np.concatenate([[0.0], np.geomspace(1e-2, 1e8, noff)])
    ends2, _ = s.march(lambda t, H: -la * H, Hs, tg_off)
    tot = ends2 @ np.ones(len(al))
    ex = np.array([dh_exact(T0 + t).sum() for t in tg_off])
    return np.max(np.abs(Hs - dh_exact(T0)) / np.maximum(np.abs(dh_exact(T0)), 1e-300)), np.max(np.abs(tot - ex) / ex)


e1 = run_dh(40, 60)
e2 = run_dh(80, 120)
report(f"decay heat: sum of {len(al)} L-stable group ODEs, DG(2), operation + shutdown vs closed form: error ratio under 2x refinement >= 16",
       e1[0] / e2[0] > 16 and e1[1] / e2[1] > 16, f"(errs {e1[0]:.1e},{e1[1]:.1e} -> {e2[0]:.1e},{e2[1]:.1e})")

# Bateman chain: A -> B -> (decay), A produced by capture rate c (U-239 / Np-239 structure)
cU, lU, lNp = 0.6, np.log(2) / (23.5 * 60), np.log(2) / (2.355 * 86400)  # illustrative
f_ch = lambda t, u: np.array([cU - lU * u[0], lU * u[0] - lNp * u[1]])
def bateman_err(ns):
    tg = geom(1.0, 30 * 86400.0, ns)
    ends, _ = SlabDG(2, "gauss", M=3).march(f_ch, np.zeros(2), tg)
    NB = cU / lNp * (1 - np.exp(-lNp * tg)) - (cU / (lNp - lU)) * (np.exp(-lU * tg) - np.exp(-lNp * tg))
    return np.max(np.abs(ends[1:, 1] - NB[1:]) / NB[1:])


eb1, eb2 = bateman_err(40), bateman_err(80)
report("two-step actinide chain (U-239 -> Np-239 structure), DG(2) vs Bateman: error ratio under 2x refinement >= 16",
       eb1 / eb2 > 16, f"(errs {eb1:.1e} -> {eb2:.1e})")

# ---------------------------------------------------------------- (4) coupled stiff closed loop
Lam = 2e-5
alphaD = 2e-4      # Doppler coefficient per unit theta (arbitrary units)
a_th, b_th = 20.0, 0.5
rho_ext = 0.0004
Phi_c = Phi


def fcoup(t, u):
    n, d, th, io, xi = u[0], u[1:7], u[7], u[8], u[9]
    rho = rho_ext - alphaD * th - xi
    out = np.empty_like(u)
    out[0] = ((rho - BETA) * n + np.sum(LAM_I * d)) / Lam
    out[1:7] = BETA_I * n - LAM_I * d
    out[7] = a_th * n - b_th * th
    out[8] = gI / nu * Phi_c * n - lI * io
    out[9] = gX / nu * Phi_c * n + lI * io - (lX + Phi_c * n) * xi
    return out


# initial equilibrium at n=1 with theta_eq = a/b ; critical: rho_ext0 = alphaD*theta_eq + chi_eq (so that rho=0)
th_eq = a_th / b_th
u0c = np.concatenate([pke_equilibrium(), [th_eq, iota_eq, chi_eq]])
rho_ext = alphaD * th_eq + chi_eq + 0.0008      # +80 pcm step on top of critical
Tc = 4000.0
sol = solve_ivp(lambda t, u: fcoup(t, u).real, [0, Tc], u0c, method="Radau", rtol=1e-12, atol=1e-18)
ref = sol.y[:, -1]
print(f"   coupled reference: n(T)={ref[0]:.8f}, theta={ref[7]:.6f}, chi={ref[9]:.6e}, stiffness ratio ~ {(BETA/Lam)/lX:.1e}")
errs = []
for ns in (20, 40, 80, 160, 320):
    tg = np.concatenate([[0.0], np.geomspace(1e-4, Tc, ns)])
    ends, _ = SlabDG(2, "gauss", M=3).march(fcoup, u0c, tg)
    errs.append(abs(ends[-1, 0] - ref[0]) / ref[0])
rate = np.log(errs[-2] / errs[-1]) / np.log(2)
report("coupled PKE + Doppler + I/Xe closed loop, DG(2) on geometric slabs vs Radau", errs[-1] < 1e-9 and all(errs[i] > errs[i + 1] for i in range(len(errs) - 1)),
       f"(errors {['%.1e' % e for e in errs]})")

sys.exit(0 if ok_all else 1)
