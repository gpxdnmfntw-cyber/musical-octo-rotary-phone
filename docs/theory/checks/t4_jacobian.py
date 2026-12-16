#!/usr/bin/env python3
"""T4 check 5: analytic Jacobian blocks of T4 Section 6 versus complex-step differentiation.

Model: kinetics block (n, d_1..d_6, iota, chi, one decay-heat group h) on right-Radau nodes (variant R, eq. 6.1),
one PDE unknown T (fuel temperature) on CGL nodes with heat balance  C T' = P_f n + P_0 h - k T  (variant C rows),
reactivity rho = rho_ext(t) + a ln(z/z0) - w_X chi with observable z = T (interpolated CGL -> Radau nodes).
Compares: kinetics-kinetics, kinetics-PDE (n-row), PDE-kinetics (heat source) and PDE-PDE blocks.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4_lib import *

N = 3
G = 6
m = G + 4 + 0 + 0  # n, d(6), iota, chi, h  -> 1+6+2+1 = 10
m = 1 + G + 2 + 1
Lam, nu = 2e-5, 2.43
gI, gX, lI, lX, Phi, wX = 0.0639, 0.00237, 4.4e-5, 2.1e-5, 7.8e-5, 1.1
a_j, l_j = 0.02, 0.05
qsrc = 1e-3
aD, z0 = -0.3, 600.0
Cc, kc, Pf, P0 = 50.0, 0.4, 30.0, 80.0
h = 0.37
t0 = 1.3

rad = radau_nodes(N)
cgl = cgl_nodes(N)
Dr, Mr, Ar, l0r = lagrange_matrices(rad)
w = Mr.sum(axis=1)
Dc, Mc, Ac, l0c = lagrange_matrices(cgl)
Imat = lagrange_eval(cgl, rad)    # [i, l] = l^CGL_l(c_i)
Jmat = lagrange_eval(rad, cgl)    # [l, i] = l^R_i(s_l)
E = np.concatenate([[Lam], np.ones(m - 1)])
rho_ext = lambda t: 0.002 * np.sin(3 * t)


def Fvec(t, y, rho):
    n = y[0]; d = y[1:1 + G]; io = y[1 + G]; chi = y[2 + G]; hh = y[3 + G]
    out = np.empty(m, dtype=complex)
    out[0] = (rho - BETA) * n + np.sum(LAM_I * d) + Lam * qsrc
    out[1:1 + G] = BETA_I * n - LAM_I * d
    out[1 + G] = gI / nu * Phi * n - lI * io
    out[2 + G] = gX / nu * Phi * n + lI * io - (lX + Phi * n) * chi
    out[3 + G] = a_j * n - l_j * hh
    return out


ynm = np.array([1.0] + list(BETA_I / LAM_I) + [0.03, 0.02, 0.7])
Tm = 550.0


def residual(x):
    Y = x[: (N + 1) * m].reshape(N + 1, m)
    T = x[(N + 1) * m:]
    zq = Imat @ T
    out_k = np.zeros((N + 1, m), dtype=complex)
    jump = l0r @ Y - ynm
    for i in range(N + 1):
        rho = rho_ext(t0 + h * rad[i]) + aD * np.log(zq[i] / z0) - wX * Y[i, 2 + G]
        out_k[i] = w[i] * (E * (Dr[i] @ Y) - h * Fvec(t0 + h * rad[i], Y[i], rho)) + l0r[i] * E * jump
    nC = Jmat @ Y[:, 0]
    hC = Jmat @ Y[:, 3 + G]
    src = (Pf * nC + P0 * hC - kc * T) / Cc
    out_p = Ac @ T + l0c * (l0c @ T - Tm) - h * (Mc @ src)
    return np.concatenate([out_k.ravel(), out_p])


def analytic_jacobian(x):
    Y = x[: (N + 1) * m].reshape(N + 1, m).real
    T = x[(N + 1) * m:].real
    zq = Imat @ T
    nk = (N + 1) * m
    Jm = np.zeros((nk + N + 1, nk + N + 1))
    for i in range(N + 1):
        rho = rho_ext(t0 + h * rad[i]) + aD * np.log(zq[i] / z0) - wX * Y[i, 2 + G]
        n = Y[i, 0]; chi = Y[i, 2 + G]
        dF = np.zeros((m, m))
        dF[0, 0] = rho - BETA
        dF[0, 1:1 + G] = LAM_I
        dF[0, 2 + G] = -wX * n
        dF[1:1 + G, 0] = BETA_I
        dF[1:1 + G, 1:1 + G] = -np.diag(LAM_I)
        dF[1 + G, 0] = gI / nu * Phi; dF[1 + G, 1 + G] = -lI
        dF[2 + G, 0] = gX / nu * Phi - Phi * chi; dF[2 + G, 1 + G] = lI; dF[2 + G, 2 + G] = -(lX + Phi * n)
        dF[3 + G, 0] = a_j; dF[3 + G, 3 + G] = -l_j
        for k in range(N + 1):
            blk = w[i] * Dr[i, k] * np.diag(E) + l0r[i] * l0r[k] * np.diag(E)
            if i == k:
                blk = blk - h * w[i] * dF
            Jm[i * m:(i + 1) * m, k * m:(k + 1) * m] += blk
        # kinetics-PDE: only the n-row, dF_n/dz = n * a/z ;  dz(c_i)/dT_l = Imat[i,l]
        for l in range(N + 1):
            Jm[i * m, nk + l] += -h * w[i] * n * (aD / zq[i]) * Imat[i, l]
    # PDE rows
    for l in range(N + 1):
        for l2 in range(N + 1):
            Jm[nk + l, nk + l2] += Ac[l, l2] + l0c[l] * l0c[l2] + h * kc / Cc * Mc[l, l2]
            for i in range(N + 1):
                Jm[nk + l, i * m + 0] += -h * Mc[l, l2] * Pf / Cc * Jmat[l2, i]
                Jm[nk + l, i * m + 3 + G] += -h * Mc[l, l2] * P0 / Cc * Jmat[l2, i]
    return Jm


rng = np.random.default_rng(0)
x0 = np.concatenate([np.tile(ynm, (N + 1, 1)).ravel() * (1 + 0.1 * rng.standard_normal((N + 1) * m)),
                     Tm * (1 + 0.02 * rng.standard_normal(N + 1))])
nx = len(x0)
Jfd = np.zeros((nx, nx))
for k in range(nx):
    xc = x0.astype(complex)
    xc[k] += 1e-30j
    Jfd[:, k] = residual(xc).imag / 1e-30
Jan = analytic_jacobian(x0)
err = np.max(np.abs(Jan - Jfd)) / np.max(np.abs(Jfd))
ok = err < 1e-12
print(f"[{'PASS' if ok else 'FAIL'}] analytic Jacobian blocks (T4 Section 6.2) vs complex-step: max relative difference {err:.2e}")
# block-wise report
nk = (N + 1) * m
for name, sl in (("kin-kin", (slice(0, nk), slice(0, nk))), ("kin-PDE", (slice(0, nk), slice(nk, nx))),
                 ("PDE-kin", (slice(nk, nx), slice(0, nk))), ("PDE-PDE", (slice(nk, nx), slice(nk, nx)))):
    e = np.max(np.abs(Jan[sl] - Jfd[sl])) / max(np.max(np.abs(Jfd[sl])), 1e-300)
    print(f"   block {name}: {e:.2e}  (nonzero entries {np.count_nonzero(Jfd[sl])})")
# rank of the border blocks
sv = np.linalg.svd(Jfd[0:nk, nk:nx], compute_uv=False)
rk = int(np.sum(sv > 1e-12 * sv[0]))
sv2 = np.linalg.svd(Jfd[nk:nx, 0:nk], compute_uv=False)
rk2 = int(np.sum(sv2 > 1e-12 * sv2[0]))
ok2 = rk <= (N + 1) and rk2 <= 2 * (N + 1)
print(f"[{'PASS' if ok2 else 'FAIL'}] border ranks: kin-PDE rank {rk} (<= (N+1)*n_obs = {N+1}), PDE-kin rank {rk2} (<= (N+1)*2 quantities n,h)")
sys.exit(0 if (ok and ok2) else 1)
