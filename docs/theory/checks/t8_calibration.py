"""T8 Section 8: calibration parameters as unknowns, target equations as rows (bordered system).

Checks Props 8.1, 8.2, 8.4, 8.5, 8.9, 8.11, 8.12, Algorithm 8.7 and Remarks 8.3, 8.6, 8.8, 8.10, 8.13
of docs/theory/T8-steady-state.md on the pumped loop of t8_common. Parameters: form loss in the
cooler (K_cool), form loss in the heater (K_heat), heat transfer coefficient of the cooler (h_cool). Targets: mass flow, pressure drop over
the heater, temperature after the cooler.
"""
import numpy as np

from t8_common import (GAMMA, Loop, System, calibrate, check, finish, jacobian, newton_direct, ptc, register)

lp = Loop()
register(lp)
ORIENT = (-1.0, 1.0, -1.0)            # sign of d(target)/d(own parameter): flow/K < 0, dp/K > 0, T/h < 0
YBAR = np.array([0.06, 0.05, 1.03])   # targets

# ---------------------------------------------------------------- uncalibrated steady state (theta_0)
sy0 = System(lp, border='lam')
x0, i0 = ptc(sy0, sy0.pack(lp.rest_state()))
w0, lam0, th0 = sy0.split(x0)
y0 = lp.targets(w0)
check("C0 uncalibrated steady state (theta_0) by continuation from rest", i0['flag'] == 'certified',
      f"targets (flow, heater dp, T cold) = {np.array2string(y0, precision=5)} for theta_0 = {th0}")

# ---------------------------------------------------------------- Prop 8.1: Schur complement = dy/dtheta
syc = System(lp, border='lam', calib=(0, 1, 2), ybar=YBAR, orient=ORIENT)
xc0 = syc.pack(w0, lam0)                       # theta_0-steady state as start of the bordered solve
nb = lp.nf + 1                                 # fields and the mass-border multiplier
Jf = jacobian(syc.H, xc0)
J, Gth, cw, cth = Jf[:nb, :nb], Jf[:nb, nb:], Jf[nb:, :nb], Jf[nb:, nb:]
Sig = cth - cw @ np.linalg.solve(J, Gth)       # includes the row orientation
Sig_y = np.diag(ORIENT) @ Sig                  # d(target)/d(theta)
fd = np.zeros((3, 3))
for j in range(3):
    ys = []
    for sgn in (+1, -1):
        th = th0.copy()
        th[j] *= 1.0 + sgn * 1e-4
        s_ = System(lp, border='lam', theta=th)
        xx, fl, _ = newton_direct(s_, x0)
        assert fl[-1] == 'initial_guess_ok', fl
        ys.append(lp.targets(s_.split(xx)[0]))
    fd[:, j] = (ys[0] - ys[1]) / (2e-4 * th0[j])
err = np.max(np.abs(fd - Sig_y) / np.max(np.abs(Sig_y), axis=1)[:, None])
check("C1 Prop 8.1: Sigma = c_theta - c_w J^-1 G_theta is the sensitivity dy/dtheta of the steady state",
      err < 1e-6, f"vs central differences of re-converged steady states: {err:.1e} (row-relative)")
dT = lp.at_face(w0, lp.el_heat[-1] + 1)[3] - lp.at_face(w0, lp.el_heat[0])[3]   # temperature rise over the heater
SCALES = np.array([y0[0], y0[1], dT])
el = Sig_y * th0[None, :] / SCALES[:, None]
print(f"     scaled sensitivities d(y_i / s_i) / d ln(theta_j); scales s = flow, heater dp, heater temperature rise {dT:.4f}:")
print("     " + np.array2string(el, precision=3, suppress_small=True).replace("\n", "\n     "))
check("C2 Prop 8.1: the bordered Jacobian is regular; det = det J * det Sigma",
      abs(np.linalg.slogdet(Jf)[1] - np.linalg.slogdet(J)[1] - np.linalg.slogdet(Sig)[1]) < 1e-8
      and np.linalg.slogdet(Jf)[0] == np.linalg.slogdet(J)[0] * np.linalg.slogdet(Sig)[0],
      f"log|det| difference {abs(np.linalg.slogdet(Jf)[1] - np.linalg.slogdet(J)[1] - np.linalg.slogdet(Sig)[1]):.1e}; "
      f"signs of the own sensitivities {np.sign(np.diag(Sig_y))}")

# ---------------------------------------------------------------- Prop 8.2: conditioning
U = syc.magnitudes(xc0)
T = np.abs(Jf) @ U
Js = Jf * U[None, :] / T[:, None]              # D17-scaled bordered Jacobian
A, B, C, D = Js[:nb, :nb], Js[:nb, nb:], Js[nb:, :nb], Js[nb:, nb:]
Ss = D - C @ np.linalg.solve(A, B)
n2 = lambda X: np.linalg.norm(X, 2)
lhs = n2(np.linalg.inv(Js))
rhs = (1 + n2(np.linalg.solve(A, B))) * max(n2(np.linalg.inv(A)), n2(np.linalg.inv(Ss))) * (1 + n2(C @ np.linalg.inv(A)))
check("C3 Prop 8.2: ||J_bordered^-1|| <= (1 + ||J^-1 G_theta||) max(||J^-1||, ||Sigma^-1||) (1 + ||c_w J^-1||)",
      lhs <= rhs, f"scaled: {lhs:.3e} <= {rhs:.3e}; ||J^-1|| = {n2(np.linalg.inv(A)):.2e}, ||Sigma^-1|| = {n2(np.linalg.inv(Ss)):.2e}, "
      f"cond(Sigma) = {np.linalg.cond(Ss):.1f}")

# ---------------------------------------------------------------- Remark 8.3: elasticity of the flow
le = Loop(g=0.0, heat=0.0, t_sink=1.0, pump_head=0.003, pump_m0=0.04)
register(le)
se = System(le, border='lam')
xe, ie = ptc(se, se.pack(le.rest_state()))
we = se.split(xe)[0]
m = le.targets(we)[0]
sce = System(le, border='lam', calib=(0,), targets=(0,))
Je = jacobian(sce.H, sce.pack(we))
ne = le.nf + 1
dm_dK = (Je[ne:, ne:] - Je[ne:, :ne] @ np.linalg.solve(Je[:ne, :ne], Je[:ne, ne:]))[0, 0]
ktot = le.cf * le.L + le.theta0[0] + le.theta0[1]
phi = le.theta0[0] / ktot
hp = -2.0 * (m / le.pump_m0) ** 2 / (1.0 - (m / le.pump_m0) ** 2)
pred = -phi / (2.0 - hp)
meas = dm_dK * le.theta0[0] / m
check("C4 Remark 8.3: d ln(flow) / d ln K = -phi / (2 - h') (loss share phi, pump curve slope h')",
      abs(meas / pred - 1.0) < 5.0 * (m / np.sqrt(GAMMA)) ** 2 + 1e-3,
      f"Schur complement {meas:.5f}, formula {pred:.5f} (phi = {phi:.3f}, h' = {hp:.3f}, Mach {m / np.sqrt(GAMMA):.3f})")
register(lp)

# ---------------------------------------------------------------- Algorithm 8.7 (staged) and its variant
xb, ib = calibrate(syc, xc0)
wb, lamb, thb = syc.split(xb)
yb = lp.targets(wb)
check("C5 Alg. 8.7: bordered Newton from the theta_0 steady state meets the targets",
      ib['flag'] == 'certified' and np.max(np.abs(yb - YBAR)) < 1e-12,
      f"{ib['solves']} bordered solve(s), {ib['newton']} Newton iterations; theta = {np.array2string(thb, precision=5)}; "
      f"|y - ybar| = {np.max(np.abs(yb - YBAR)):.1e}")
YFAR = np.array([0.02, 0.012, 0.95])
syf = System(lp, border='lam', calib=(0, 1, 2), ybar=YFAR, orient=ORIENT)
xfd, flf, _ = newton_direct(syf, xc0)
xf, if_ = calibrate(syf, xc0)
check("C6 Alg. 8.7 / Prop 8.9: distant targets are reached along the target path with halved increments",
      if_['flag'] == 'certified' and np.max(np.abs(lp.targets(syf.split(xf)[0]) - YFAR)) < 1e-12,
      f"targets {YFAR}: one direct solve returns '{flf[-1]}'; path {np.array2string(np.array(if_['path']), precision=4)}, "
      f"{if_['solves']} solves, {if_['failures']} failed; theta = {np.array2string(syf.split(xf)[2], precision=4)} "
      f"(K_heat < 0: these targets are not admissible; the case only exercises the path)")
xp, ip = ptc(syc, syc.pack(lp.rest_state()))
dif = np.max(np.abs(xp - xb) / syc.magnitudes(xb))
check("C7 Remark 8.8: one continuation from rest with the oriented calibration rows active reaches the same root",
      ip['flag'] == 'certified' and dif < 1e-8,
      f"{ip['steps']} pseudo-steps, {ip['newton']} Newton iterations, {ip['rejected']} rejections; scaled difference {dif:.1e}")


# ---------------------------------------------------------------- Prop 8.5: orientation and pseudo-time stability
def pseudo_spectrum(orient, calib=(0, 1, 2), border='lam'):
    s_ = System(lp, border=border, calib=calib, ybar=YBAR, orient=orient, theta=thb)
    x_ = s_.pack(wb, lamb, thb)
    Jx = jacobian(s_.H, x_)
    Ux = s_.magnitudes(x_)
    M = (np.abs(Jx) @ Ux) / Ux
    return np.linalg.eigvals(Jx / M[:, None]), np.linalg.slogdet(Jx)[0]


ev_ok, sgn_ok = pseudo_spectrum(ORIENT)
real_neg = lambda ev: int(np.sum((ev.real < 0) & (np.abs(ev.imag) < 1e-10 * np.abs(ev).max())))
res = []
for flip in range(3):
    o = list(ORIENT)
    o[flip] = -o[flip]
    ev, sgn = pseudo_spectrum(o)
    res.append((real_neg(ev), sgn))
check("C8 Prop 8.5: reversing one calibration row changes the sign of det and gives a real unstable pseudo-mode",
      all(r[0] % 2 == 1 and r[1] == -sgn_ok for r in res) and real_neg(ev_ok) == 0,
      f"real eigenvalues of M^-1 J_b with Re < 0: oriented {real_neg(ev_ok)}; one row reversed {[r[0] for r in res]}")
sw = System(lp, border='lam', calib=(0, 1, 2), ybar=YBAR, orient=(1.0, 1.0, -1.0))
xw, iw = ptc(sw, sw.pack(lp.rest_state()), max_steps=25)
check("C9 Prop 8.5: continuation with the flow row reversed does not converge (numerical observation)",
      iw['flag'] != 'certified', f"flag '{iw['flag']}' after {iw['steps']} steps and {iw['rejected']} rejections; K_cool = {sw.split(xw)[2][0]:.2e}")
bad = ev_ok[ev_ok.real < 0]
ev_lam, _ = pseudo_spectrum(ORIENT, calib=())
so = System(lp, border='open', theta=thb)
xo, io = ptc(so, so.pack(lp.rest_state()))
Jo = jacobian(so.H, xo)
Mo = (np.abs(Jo) @ so.magnitudes(xo)) / so.magnitudes(xo)
ev_open = np.linalg.eigvals(Jo / Mo[:, None])
dcrit = np.max(2.0 * (-bad.real) / np.abs(bad) ** 2) if len(bad) else 0.0
check("C9b Remark 8.6: oriented rows with pseudo-mass still leave oscillatory unstable pseudo-modes (documented)",
      len(bad) >= 2 and real_neg(ev_ok) == 0 and np.min(ev_open.real) > 0,
      f"{len(bad)} complex eigenvalues with Re < 0 (largest growth rate {-np.min(bad.real):.2e}); "
      f"{int(np.sum(ev_lam.real < 0))} with the mass border alone; none for the loop with a pressure boundary "
      f"(min Re {np.min(ev_open.real):.1e}); backward Euler damps them all for dtau > {dcrit:.1f}")

# ---------------------------------------------------------------- Prop 8.4: rows without pseudo-mass
Ub = syc.magnitudes(xb)
Jx = jacobian(syc.H, xb)
Mx = (np.abs(Jx) @ Ub) / Ub
norms, conds_alg, conds_mass = [], [], []
dts = [1e-1, 1e-2, 1e-3]
for dtau in dts:
    sh = Mx / dtau
    Ash = Jx[:nb, :nb] + np.diag(sh[:nb])
    Sg = Jx[nb:, nb:] - Jx[nb:, :nb] @ np.linalg.solve(Ash, Jx[:nb, nb:])
    norms.append(np.abs(np.diag(Sg)) * Ub[nb:] / (np.abs(Jx) @ Ub)[nb:])
    alg = Jx + np.diag(np.concatenate([sh[:nb], np.zeros(3)]))
    mas = Jx + np.diag(sh)
    sc = lambda X: np.linalg.cond(X * Ub[None, :] / (np.abs(X) @ Ub)[:, None])
    conds_alg.append(sc(alg))
    conds_mass.append(sc(mas))
orders = np.polyfit(np.log(dts), np.log(np.array(norms)), 1)[0]
check("C10 Prop 8.4: without pseudo-mass on the calibration rows Sigma(dtau) = O(dtau^d), d >= 1",
      np.all(orders > 0.9) and conds_alg[-1] > 1e3 * conds_mass[-1],
      f"orders d = {np.array2string(orders, precision=2)}; scaled condition number at dtau = 1e-3: "
      f"{conds_alg[-1]:.1e} without, {conds_mass[-1]:.1e} with the D17 pseudo-mass")

# ---------------------------------------------------------------- Prop 8.11: preconditioner
# element-block Jacobi for the field block of a pseudo-step (dtau = 10); the identity is algebraic
n = syc.n
Jx = Jx + np.diag(Mx / 10.0)
PJ = np.zeros((nb, nb))
blk = 3 * lp.n1
for e in range(lp.K):
    sl = slice(e * blk, (e + 1) * blk)
    PJ[sl, sl] = Jx[sl, sl]
# the mass border belongs to the node element: its row and column go into that element's block
PJ[lp.nf, :lp.nf], PJ[:lp.nf, lp.nf] = Jx[lp.nf, :lp.nf], Jx[:lp.nf, lp.nf]
Pb = Jx.copy()
Pb[:nb, :nb] = PJ
Op = Jx @ np.linalg.inv(Pb)
E = Jx[:nb, :nb] - PJ
Sgt = Jx[nb:, nb:] - Jx[nb:, :nb] @ np.linalg.solve(PJ, Jx[:nb, nb:])
top = Jx[:nb, :nb] @ np.linalg.inv(PJ) + E @ np.linalg.solve(PJ, Jx[:nb, nb:]) @ np.linalg.solve(Sgt, Jx[nb:, :nb] @ np.linalg.inv(PJ))
low = np.max(np.abs(Op[nb:, :nb])) + np.max(np.abs(Op[nb:, nb:] - np.eye(3)))
rank = np.linalg.matrix_rank(Op[:nb, :nb] - Jx[:nb, :nb] @ np.linalg.inv(PJ), tol=1e-8)
check("C11 Prop 8.11: J_b P_b^-1 is block upper triangular with unit calibration block; rank-p change of the field block",
      low < 1e-9 and np.max(np.abs(Op[:nb, :nb] - top)) < 1e-8 and rank <= 3,
      f"lower blocks {low:.1e}; field block formula {np.max(np.abs(Op[:nb, :nb] - top)):.1e}; rank of the change {rank}")


def gmres_its(Aop, rhs, tol=1e-10):
    """Iterations of full GMRES (Arnoldi, modified Gram-Schmidt) to a relative residual tol."""
    beta = np.linalg.norm(rhs)
    Q = [rhs / beta]
    H = np.zeros((len(rhs) + 1, len(rhs)))
    for k in range(len(rhs)):
        v = Aop @ Q[k]
        for i in range(k + 1):
            H[i, k] = Q[i] @ v
            v = v - H[i, k] * Q[i]
        H[k + 1, k] = np.linalg.norm(v)
        e1 = np.zeros(k + 2)
        e1[0] = beta
        yk, *_ = np.linalg.lstsq(H[:k + 2, :k + 1], e1, rcond=None)
        if np.linalg.norm(H[:k + 2, :k + 1] @ yk - e1) <= tol * beta or H[k + 1, k] == 0:
            return k + 1
        Q.append(v / H[k + 1, k])
    return len(rhs)


rng = np.random.default_rng(3)
rhs = rng.standard_normal(n)
k_unb = gmres_its(Jx[:nb, :nb] @ np.linalg.inv(PJ), rhs[:nb])
k_bor = gmres_its(Op, rhs)
Pex = Jx.copy()
k_ex = gmres_its(Jx @ np.linalg.inv(Pex), rhs)
check("C12 Prop 8.11: GMRES needs at most p more iterations with the border; one with the exact field solve",
      k_bor <= k_unb + 3 and k_ex == 1, f"element-block Jacobi: {k_unb} iterations without, {k_bor} with the 3 calibration pairs; exact: {k_ex}")

# ---------------------------------------------------------------- Prop 8.12: stage 2 (no shift)
J0 = Jx - np.diag(Mx / 10.0)                    # unshifted bordered Jacobian at the calibrated state
A0, B0, C0, D0 = J0[:nb, :nb], J0[:nb, nb:], J0[nb:, :nb], J0[nb:, nb:]
blkcond = []
for e in range(lp.K):
    sl = slice(e * blk, (e + 1) * blk)
    X = A0[sl, sl] * Ub[None, sl]
    blkcond.append(np.linalg.cond(X / np.max(np.abs(X), axis=1, keepdims=True)))
Sig = D0 - C0 @ np.linalg.solve(A0, B0)
Jc0 = jacobian(syc.H, xc0)                      # Jacobian at the theta_0 state: lagged sensitivities
Sig_lag = Jc0[nb:, nb:] - Jc0[nb:, :nb] @ np.linalg.solve(Jc0[:nb, :nb], Jc0[:nb, nb:])


def tri(Sg):
    P = J0.copy()
    P[nb:, :nb] = 0.0
    P[nb:, nb:] = Sg
    return P


k_tri = gmres_its(J0 @ np.linalg.inv(tri(Sig)), rhs)
k_lag = gmres_its(J0 @ np.linalg.inv(tri(Sig_lag)), rhs)
check("C15 Prop 8.12: block-triangular preconditioner with exact field solve: 2 iterations with Sigma, "
      "at most p + 2 with the lagged Sigma of the theta_0 state",
      k_tri == 2 and k_lag <= 5, f"{k_tri} and {k_lag} GMRES iterations (p = 3); "
      f"cond(Sigma Sigma_lag^-1) = {np.linalg.cond(Sig @ np.linalg.inv(Sig_lag)):.2f}")
PJ0 = np.zeros((nb, nb))
for e in range(lp.K):
    sl = slice(e * blk, (e + 1) * blk)
    PJ0[sl, sl] = A0[sl, sl]
PJ0[lp.nf, :lp.nf], PJ0[:lp.nf, lp.nf] = A0[lp.nf, :lp.nf], A0[:lp.nf, lp.nf]
PJ0[lp.nf, lp.nf] = A0[lp.nf, lp.nf]
SigP = D0 - C0 @ np.linalg.lstsq(PJ0, B0, rcond=None)[0]
zero_rows = int(np.sum(np.max(np.abs(SigP), axis=1) < 1e-12 * np.max(np.abs(Sig), axis=1)))
check("C16 Remark 8.13: without a shift, the Schur complement built with element-block Jacobi is singular; "
      "the element blocks themselves are regular (numerical observation)",
      zero_rows >= 1 and max(blkcond) < 1e6 and np.linalg.cond(Sig) < 1e6,
      f"{zero_rows} of 3 rows of c_theta - c_w P_J^-1 G_theta vanish (target outside the element of its "
      f"parameter); cond(Sigma) = {np.linalg.cond(Sig):.1e}; scaled condition numbers of the element blocks "
      f"{min(blkcond):.0f} .. {max(blkcond):.0f}")

# ---------------------------------------------------------------- Remark 8.10: admissibility, pairing
sun = System(lp, border='lam', calib=(0,), targets=(0,), ybar=np.array([0.09, 0, 0]), orient=ORIENT)
xu, iu = calibrate(sun, sun.pack(w0, lam0))
check("C13 Remark 8.10: a flow target above the flow at K = 0 has a root with a negative loss coefficient",
      iu['flag'] == 'certified' and sun.split(xu)[2][0] < 0,
      f"target 0.09: K_cool = {sun.split(xu)[2][0]:.3f} (inadmissible, reported; stage 2 certifies it with "
      f"{iu['solves']} solves, {iu['failures']} failed, path {[round(float(v), 4) for v in iu['path']]})")
# two loss coefficients against (flow, temperature): without gravity the temperature after the
# cooler depends on the loss coefficients mainly through the flow
lg = Loop(g=0.0)
register(lg)
sg0 = System(lg, border='lam')
xg, ig = ptc(sg0, sg0.pack(lg.rest_state()))
wg, lamg, thg = sg0.split(xg)
ng = lg.nf + 1


def scaled_sigma(calib, targets):
    s_ = System(lg, border='lam', calib=calib, targets=targets, orient=(1, 1, 1))
    Jg = jacobian(s_.H, s_.pack(wg, lamg, thg))
    Sg = Jg[ng:, ng:] - Jg[ng:, :ng] @ np.linalg.solve(Jg[:ng, :ng], Jg[:ng, ng:])
    yg = lg.targets(wg)
    sc = np.array([yg[0], yg[1], lg.at_face(wg, lg.el_heat[-1] + 1)[3] - lg.at_face(wg, lg.el_heat[0])[3]])
    return Sg * thg[list(calib)][None, :] / sc[list(targets)][:, None]


c_bad, c_good = np.linalg.cond(scaled_sigma((0, 1), (0, 2))), np.linalg.cond(scaled_sigma((0, 2), (0, 2)))
mach = lg.targets(wg)[0] / np.sqrt(GAMMA)
check("C14 Remark 8.10: a pairing in which two parameters act mainly through one quantity is worse conditioned",
      ig['flag'] == 'certified' and c_bad > c_good,
      f"loop without gravity, Mach {mach:.3f}: cond of the scaled Sigma = {c_bad:.1e} for (K_cool, K_heat) -> (flow, T cold), "
      f"{c_good:.1f} for (K_cool, h_cool) -> (flow, T cold)")

finish()
