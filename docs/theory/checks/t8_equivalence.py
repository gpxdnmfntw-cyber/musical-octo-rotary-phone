"""T8 Section 2 and Section 6: steady root of the slab equations = root of the spatial residual;
slab Jacobian at a steady state; null transient and the drift bound.

Checks Props 2.1, 2.2, 2.4, 5.3, 6.1, 6.2 and Remark 6.3 of docs/theory/T8-steady-state.md on the
pumped loop of t8_common (Euler ring with pump, friction, form losses, gravity, heater, cooler),
with the time-DG operators of T1 (L_tau, l^-) for degrees N_t = 0..4.
"""
from math import factorial

import numpy as np

from t8_common import (FNORMTOL, GAMMA_N, Loop, d17_scales, field_labels, steady_test, System, check, finish, jacobian, ptc, register, slab_residual, slab_solve,
                       time_ops)

rng = np.random.default_rng(8)

# ---------------------------------------------------------------- model: open loop (reservoir at the node)
lp = Loop(K=8, N=2)
register(lp)
sy = System(lp, border='open')
G = sy.H                      # spatial residual, dw/dt = -G(w); accepts batches
n = sy.n
xs, info = ptc(sy, sy.pack(lp.rest_state()))
check("E0 steady root of the open loop found by continuation", info['flag'] == 'certified',
      f"{info['steps']} pseudo-steps, max|G/T| = {info['rho'][-1]:.1e}")
U = sy.magnitudes(xs)
J = jacobian(G, xs)

# ---------------------------------------------------------------- Prop 2.1 (a): R(w x 1; w) = (dt/2) e_0 x G(w)
w = xs * (1.0 + 0.05 * rng.standard_normal(n))            # not a root
Gw = G(w)
worst = 0.0
for Nt in range(5):
    for dt in (0.1, 10.0):
        Uc = np.zeros((Nt + 1, n))
        Uc[0] = w
        R = slab_residual(G, Uc, w, dt, Nt)
        ref = np.zeros_like(R)
        ref[0] = 0.5 * dt * Gw
        worst = max(worst, np.max(np.abs(R - ref)) / (dt * np.max(np.abs(Gw))))
check("E1 Prop 2.1(a): slab residual of a tau-constant state = (dt/2) G(w) in the T_0 mode only",
      worst < 1e-12, f"N_t = 0..4, dt = 0.1 and 10, max relative deviation {worst:.1e}")

# ---------------------------------------------------------------- Prop 2.1 (b): previous trace differs
d = 1e-3 * U * rng.standard_normal(n)
worst, indep = 0.0, np.inf
for Nt in range(1, 5):
    Lt, lm, V, Vi, one = time_ops(Nt)
    Uc = np.zeros((Nt + 1, n))
    Uc[0] = w
    R = slab_residual(G, Uc, w - d, 1.0, Nt)
    ref = np.outer(lm, d)
    ref[0] += 0.5 * Gw
    worst = max(worst, np.max(np.abs(R - ref)) / np.max(np.abs(ref)))
    indep = min(indep, np.linalg.norm(lm[1:]) / abs(lm[0]))   # l^- is not a multiple of T_0
check("E2 Prop 2.1(b): R = lhat^- (w - w_prev) + (dt/2) e_0 G(w); lhat^- has non-constant modes",
      worst < 1e-12 and indep > 1.0, f"deviation {worst:.1e}; min |lhat^-_(k>0)| / |lhat^-_0| = {indep:.2f}")
Lt0, lm0, *_ = time_ops(0)
check("E3 Prop 2.1(c): N_t = 0 is backward Euler, R = (w - w_prev)/2 + (dt/2) G(w)",
      Lt0[0, 0] == 0.5 and lm0[0] == 0.5)

# ---------------------------------------------------------------- Prop 2.2: slab Jacobian = Kronecker sum
worst, smin_all = 0.0, np.inf
dt = 2.0
for Nt in range(4):
    Lt, lm, V, Vi, one = time_ops(Nt)
    y = np.zeros((Nt + 1, n))
    y[0] = xs
    fun = lambda z: slab_residual(G, z.reshape(z.shape[:-1] + (Nt + 1, n)), xs, dt, Nt).reshape(z.shape)
    Js = jacobian(fun, y.ravel())
    Jk = np.kron(Lt, np.eye(n)) + 0.5 * dt * np.kron(np.eye(Nt + 1), J)
    worst = max(worst, np.max(np.abs(Js - Jk)) / np.max(np.abs(Jk)))
    Dl, Dr = np.tile(1.0 / (np.abs(J) @ U), Nt + 1), np.tile(U, Nt + 1)
    sv = np.linalg.svd(Dl[:, None] * Js * Dr[None, :], compute_uv=False)
    smin_all = min(smin_all, sv[-1] / sv[0])
check("E4 Prop 2.2(a): slab Jacobian at a steady state = L_tau (x) I + (dt/2) I (x) J",
      worst < 1e-12, f"N_t = 0..3, max relative deviation {worst:.1e}")
ev = np.linalg.eigvals(J)
re_lt = min(np.min(np.real(np.linalg.eigvals(time_ops(Nt)[0]))) for Nt in range(7))
check("E5 Prop 2.2(b): spec(L_tau) in Re > 0 (N_t = 0..6) and spec(J) in Re > 0 at this root",
      re_lt > 0 and np.min(ev.real) > 0, f"min Re spec(L_tau) = {re_lt:.3f}, min Re spec(J) = {np.min(ev.real):.2e}")
check("E6 Prop 2.2(b): the slab Jacobian is then nonsingular",
      smin_all > 1e-10, f"smallest/largest singular value of the scaled slab Jacobian >= {smin_all:.1e}")
# an unstable steady state makes the slab Jacobian singular for particular slab sizes
sing = []
for Nt in (0, 2):
    th = np.linalg.eigvals(time_ops(Nt)[0])
    th = th[np.argmin(np.abs(th.imag))].real          # a real eigenvalue of L_tau
    mu, dt1 = -1.0, 2.0 * th                          # G(u) = mu u, mu < 0: unstable root u = 0
    sing.append(abs(np.linalg.det(time_ops(Nt)[0] + 0.5 * dt1 * mu * np.eye(Nt + 1))))
check("E7 Prop 2.2(c): for an unstable root (G' = -1) the slab matrix is singular at dt = 2 theta",
      max(sing) < 1e-12, f"|det| = {sing[0]:.1e} (N_t = 0, dt = 1), {sing[1]:.1e} (N_t = 2)")

# ---------------------------------------------------------------- a slab started at the root stays there
worst_end, worst_modes = 0.0, 0.0
for Nt in range(4):
    Uc, uend = slab_solve(G, xs, 5.0, Nt)
    worst_end = max(worst_end, np.max(np.abs(uend - xs) / U))
    if Nt:
        worst_modes = max(worst_modes, np.max(np.abs(Uc[1:]) / U))
check("E8 Prop 2.1: the slab solution started at the root is the root, constant in tau",
      worst_end < 1e-11 and worst_modes < 1e-11,
      f"N_t = 0..3, dt = 5: end-state change {worst_end:.1e}, non-constant tau modes {worst_modes:.1e} (scaled)")


# ---------------------------------------------------------------- Prop 2.4: linearized slab-end map = Pade(-dt J)
def pade(Nt, A):
    """R_{N,N+1}(A) of T1 Prop 4.2 for a matrix argument."""
    N = Nt
    num = sum(factorial(N) * factorial(2 * N + 1 - i) / (factorial(2 * N + 1) * factorial(i) * factorial(N - i))
              * np.linalg.matrix_power(A, i) for i in range(N + 1))
    den = sum(factorial(N + 1) * factorial(2 * N + 1 - i) / (factorial(2 * N + 1) * factorial(i) * factorial(N + 1 - i))
              * np.linalg.matrix_power(-A, i) for i in range(N + 2))
    return np.linalg.solve(den, num)


def end_map(Nt, dt):
    Lt, lm, V, Vi, one = time_ops(Nt)
    A = np.kron(Lt, np.eye(n)) + 0.5 * dt * np.kron(np.eye(Nt + 1), J)
    return np.kron(one, np.eye(n)) @ np.linalg.solve(A, np.kron(lm[:, None], np.eye(n)))


worst = 0.0
for Nt in range(3):
    P = end_map(Nt, 0.2)
    Pp = pade(Nt, -0.2 * J)
    worst = max(worst, np.max(np.abs(P - Pp)) / np.max(np.abs(Pp)))
check("E9 Prop 2.4: linearized slab-end map = R_{N_t,N_t+1}(-dt J)", worst < 1e-9,
      f"N_t = 0..2, max relative deviation {worst:.1e}")
Nt, dt = 1, 4.0
P = end_map(Nt, dt)
e0 = 1e-6 * U * rng.standard_normal(n)
_, uend = slab_solve(G, xs + e0, dt, Nt)
lin = np.max(np.abs((uend - xs) - P @ e0) / U) / np.max(np.abs(e0) / U)
check("E10 Prop 2.4: the nonlinear slab-end map has this derivative at the root", lin < 1e-4,
      f"|Phi(w*+e) - w* - P e| / |e| = {lin:.1e} for |e| = 1e-6 (second order)")

# ---------------------------------------------------------------- Prop 6.1, 6.2: null transient, drift bound
# scaled norm |v| = ||v / U||_2
nrm = lambda v: np.linalg.norm(v / U)
Ps = P * (1.0 / U)[:, None] * U[None, :]
rho_P = np.max(np.abs(np.linalg.eigvals(P)))
CP, Q = 1.0, np.eye(n)
for _ in range(4000):
    Q = Q @ Ps
    CP = max(CP, np.linalg.norm(Q, 2))
check("E11 the root is stable under the slab map: spectral radius of P < 1, powers bounded",
      rho_P < 1.0 and np.linalg.norm(Q, 2) < 1e-3, f"rho(P) = {rho_P:.6f}, C_P = sup ||P^n|| = {CP:.2f} (N_t = 1, dt = 4)")
# start with a residual of the size KINSOL's default test accepts
S = np.abs(J) @ U
e0 = np.linalg.solve(J, 1e-6 * S * rng.standard_normal(n))
w0 = xs + e0
g0 = G(w0)
Jinv_s = np.linalg.norm(np.linalg.inv(J) * (1.0 / U)[:, None] * S[None, :], 2)   # ||D_u J^-1 D_f^-1||
gn = np.linalg.norm(g0 / S)
wn, drift, first = w0.copy(), 0.0, None
for k in range(400):
    Uc, wnew = slab_solve(G, wn, dt, Nt)
    if first is None:
        # slab identity: w_1 - w_0 = -(dt/2) int G(u(tau)) dtau, exactly (Prop 6.1)
        from t1_common import int_T
        Lt, lm, V, Vi, one = time_ops(Nt)
        Gint = int_T(Nt) @ (Vi @ G(V @ Uc))
        first = np.max(np.abs((wnew - wn) + 0.5 * dt * Gint) / U) / nrm(wnew - wn)
    wn = wnew
    drift = max(drift, nrm(wn - w0))
bound = (1.0 + CP) * Jinv_s * gn
check("E12 Prop 6.1: slab identity w_1 - w_0 = -(dt/2) int G(u) dtau", first < 1e-9, f"relative defect {first:.1e}")
check("E13 Prop 6.2: drift of the null transient <= (1 + C_P) ||J^-1|| ||G(w_0)|| (scaled norms)",
      drift <= 1.001 * bound,
      f"drift {drift:.3e}, bound {bound:.3e} (C_P = {CP:.2f}, ||J^-1|| = {Jinv_s:.2e}, ||G(w_0)|| = {gn:.2e})")
P400 = np.linalg.norm(np.linalg.matrix_power(Ps, 400), 2)
check("E14 Prop 6.2: the null transient returns to the root at the rate of the linearized map",
      nrm(wn - xs) <= 1.001 * P400 * nrm(e0) and P400 < 1.0,
      f"|w_400 - w*| / |w_0 - w*| = {nrm(wn - xs) / nrm(e0):.3f} <= ||P^400|| = {P400:.3f}; drift / |e_0| = {drift / nrm(e0):.3f}")


# ---------------------------------------------------------------- Remark 6.3: what a null transient can see
def R_scalar(Nt, z):
    Lt, lm, V, Vi, one = time_ops(Nt)
    return one @ np.linalg.solve(Lt - 0.5 * z * np.eye(Nt + 1), lm)


zs = np.linspace(1e-3, 60.0, 600001)
zstar = []
for Nt in range(4):
    Lt, lm, V, Vi, one = time_ops(Nt)
    # |R(z)| on the positive real axis, evaluated through the Pade formula
    N = Nt
    num = sum(factorial(N) * factorial(2 * N + 1 - i) / (factorial(2 * N + 1) * factorial(i) * factorial(N - i)) * zs ** i
              for i in range(N + 1))
    den = sum(factorial(N + 1) * factorial(2 * N + 1 - i) / (factorial(2 * N + 1) * factorial(i) * factorial(N + 1 - i))
              * (-zs) ** i for i in range(N + 2))
    big = np.abs(num) > np.abs(den)
    zstar.append(zs[np.nonzero(big)[0][-1]])
    assert abs(R_scalar(Nt, 0.7) - num[np.argmin(np.abs(zs - 0.7))] / den[np.argmin(np.abs(zs - 0.7))]) < 1e-3
check("E15 Remark 6.3: |R_{N,N+1}(z)| > 1 on the positive real axis exactly for 0 < z < z*_N",
      abs(zstar[0] - 2.0) < 1e-3 and abs(zstar[1] - 6.0) < 1e-3 and all(np.diff(zstar) > 0),
      "z*_N = " + ", ".join(f"{z:.3f}" for z in zstar) + " for N_t = 0..3")
hidden = abs(R_scalar(1, 8.0))
check("E16 Remark 6.3: an instability with sigma dt = 8 is damped by the N_t = 1 slab map",
      hidden < 1.0, f"|R_{{1,2}}(8)| = {hidden:.3f}")

# Remark 6.4(iii'): complex growth rates. The set {z : |R_{N,N+1}(z)| > 1} on a grid of the plane.
gx, gy = np.meshgrid(np.linspace(-5.0, 25.0, 1501), np.linspace(-25.0, 25.0, 2501))
gz = gx + 1j * gy
inside_disc, in_rhp, im_ext, tails = True, True, [], []
for Nt in range(4):
    N = Nt
    num = sum(factorial(N) * factorial(2 * N + 1 - i) / (factorial(2 * N + 1) * factorial(i) * factorial(N - i)) * gz ** i
              for i in range(N + 1))
    den = sum(factorial(N + 1) * factorial(2 * N + 1 - i) / (factorial(2 * N + 1) * factorial(i) * factorial(N + 1 - i))
              * (-gz) ** i for i in range(N + 2))
    big = np.abs(num) > np.abs(den) * (1 + 1e-12)
    in_rhp &= bool(np.all(gx[big] > 0))
    inside_disc &= bool(np.all(np.abs(gz[big]) < zstar[Nt] + 0.03))
    im_ext.append(np.abs(gy[big]).max())
    assert abs(R_scalar(Nt, 0.7 + 0.4j) - (lambda a, b: a / b)(*[
        sum(c * (0.7 + 0.4j) ** i for i, c in enumerate(cs)) for cs in (
            [factorial(N) * factorial(2 * N + 1 - i) / (factorial(2 * N + 1) * factorial(i) * factorial(N - i)) for i in range(N + 1)],
            [factorial(N + 1) * factorial(2 * N + 1 - i) / (factorial(2 * N + 1) * factorial(i) * factorial(N + 1 - i)) * (-1) ** i
             for i in range(N + 2)])])) < 1e-12
check("E18 Remark 6.4: for complex z, |R_{N,N+1}(z)| > 1 only in Re z > 0 and inside the disc |z| < z*_N",
      in_rhp and inside_disc,
      "largest |Im z| with |R| > 1: " + ", ".join(f"{v:.2f}" for v in im_ext) + " for N_t = 0..3 (grid 0.02)")

# ---------------------------------------------------------------- Prop 5.3: certificate => null-transient slab accepted
ok, rho, Fs, Js, Us, Ts = steady_test(sy, xs)
lab = field_labels(sy)
worst_T, worst_test, npass, ntot = np.inf, 0.0, 0, 0
t0_ratio = {}
for Nt in range(4):
    Lt, lm, V, Vi, one = time_ops(Nt)
    for dt in 10.0 ** np.arange(-6, 7):
        Jslab = np.kron(Lt, np.eye(n)) + 0.5 * dt * np.kron(np.eye(Nt + 1), Js)
        Uslab = np.tile(Us, Nt + 1)
        R0 = np.zeros((Nt + 1) * n)
        R0[:n] = 0.5 * dt * Fs                                   # Prop 2.1(a)
        labs = np.concatenate([lab + k * (lab.max() + 1) for k in range(Nt + 1)])
        S, T = d17_scales(R0, Jslab, Uslab, labs)
        ratio = np.min(T[:n] / (0.5 * dt * Ts))
        t0_ratio[Nt] = min(t0_ratio.get(Nt, np.inf), ratio)
        if Nt >= 1:
            worst_T = min(worst_T, ratio)
        val = np.max(np.abs(R0 / S)) / (0.01 * FNORMTOL)
        ntot += 1
        npass += val <= 1.0
        worst_test = max(worst_test, val)
row0 = min(np.sum(np.abs(time_ops(Nt)[0][0, 1:])) / time_ops(Nt)[0][0, 0] for Nt in range(1, 9))
check("E17 Prop 5.3: T_slab >= (dt/2) T_steady on the T_0 rows (N_t >= 1), and the certified state passes the "
      "initial-guess test of the null-transient slab for every dt",
      ok and worst_T >= 1.0 - 1e-12 and npass == ntot and row0 >= 1.0 - 1e-12,
      f"N_t = 0..3, dt = 1e-6..1e6: {npass}/{ntot} slabs accepted at the initial guess, max test value "
      f"{worst_test:.2f} (<= 1 passes); min T_slab/((dt/2) T_steady) = {worst_T:.3f} for N_t >= 1, "
      f"{t0_ratio[0]:.3f} for N_t = 0; min diag J = {np.min(np.diag(Js)):.2e}; "
      f"min over N_t = 1..8 of sum_(k>0) |L_0k| / L_00 = {row0:.3f}")

finish()
