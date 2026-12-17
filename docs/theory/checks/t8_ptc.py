"""T8 Sections 3, 4, 5 and 7: degeneracies of the steady Jacobian, pseudo-transient continuation
with the D17 pseudo-mass diag(T/U), certification, natural circulation at low Mach number.

Checks Props 3.1, 3.2, 3.4, 4.1, 4.2, 4.4, 4.5, Def. 5.1 and Section 7 of
docs/theory/T8-steady-state.md on the pumped loop of t8_common.
"""
import numpy as np

from t8_common import (FNORMTOL, GAMMA, GAMMA_N, Loop, System, check, d17_scales, field_labels, finish, jacobian,
                       newton_direct, ptc, register, steady_test)

rng = np.random.default_rng(88)
lp = Loop()
register(lp)
rest = lp.rest_state()

# ---------------------------------------------------------------- continuation from rest (Alg. 4.8)
sy = System(lp, border='lam')
x0 = sy.pack(rest)
xr, info = ptc(sy, x0)
w, lam, th = sy.split(xr)
y = lp.targets(w)
check("P1 continuation from rest reaches a certified steady state (pump, heater, cooler, gravity)",
      info['flag'] == 'certified' and info['rejected'] == 0,
      f"{info['steps']} pseudo-steps, {info['newton']} Newton iterations, 0 rejections; flow {y[0]:.5f}, "
      f"Mach {y[0] / np.sqrt(GAMMA):.3f}, T after cooler {y[2]:.4f}; last dtau {info['dtau'][-1]:.1e}")
U = sy.magnitudes(xr)
# direct solve from a different start: the root with the flow imposed and the temperature uniform
wg = lp.shape(rest.copy())
wg[:, 1, 0] = 0.06
xd, flags, its = newton_direct(sy, sy.pack(wg.ravel()))
diff = np.max(np.abs(xd - xr) / U)
check("P2 a direct Newton solve from a state with the flow imposed finds the same root",
      flags[-1] == 'initial_guess_ok' and diff < 1e-9, f"flags {flags}, {its} iterations, scaled difference {diff:.1e}")
xf, flags0, its0 = newton_direct(sy, x0)
check("P3 the direct Newton solve started from rest does not converge (numerical observation)",
      flags0[-1] not in ('success', 'initial_guess_ok'), f"KINSOL logic returns '{flags0[-1]}' after {its0} iterations")
check("P4 Def. 5.1: repeated default solves reach the certified state in at most three solves",
      len(flags) <= 4 and flags[-1] == 'initial_guess_ok', f"{flags}")

# ---------------------------------------------------------------- Prop 3.1: closed loop, mass functional
syc = System(lp, border=None)
from t1_common import int_T
c = np.zeros((lp.K, 3, lp.n1))
c[:, 0, :] = 0.5 * lp.ds * int_T(lp.N)
c = c.ravel()
wr = w * (1.0 + 0.05 * rng.standard_normal(w.size))
gr = syc.H(wr)
Jc = jacobian(syc.H, w)
Tc = np.abs(Jc) @ lp.magnitudes(w)
check("P5 Prop 3.1: c^T G(w) = 0 for every state of the closed loop (c = mass functional), so c^T J = 0",
      abs(c @ gr) < 1e-13 * np.sum(np.abs(c * gr)) + 1e-18 and np.max(np.abs(c @ Jc)) < 1e-12 * np.max(np.abs(Jc)),
      f"|c^T G| / sum|c_i G_i| = {abs(c @ gr) / np.sum(np.abs(c * gr)):.1e} at a random state; max|c^T J| = {np.max(np.abs(c @ Jc)):.1e}")
sv = np.linalg.svd(Jc * lp.magnitudes(w)[None, :] / Tc[:, None], compute_uv=False)
check("P6 Prop 3.1: the steady Jacobian of the closed loop has exactly one zero singular value",
      sv[-1] < 1e-12 * sv[0] and sv[-2] > 1e-9 * sv[0], f"scaled singular values: last {sv[-1]:.1e}, next {sv[-2]:.1e}, largest {sv[0]:.2f}")
# Prop 3.2: bordering
Jb = jacobian(sy.H, xr)
Tb = np.abs(Jb) @ U
svb = np.linalg.svd(Jb * U[None, :] / Tb[:, None], compute_uv=False)
u_, s_, vt = np.linalg.svd(Jc)
lnull, rnull = u_[:, -1], vt[-1]
b = Jb[:lp.nf, lp.nf]
crow = Jb[lp.nf, :lp.nf]
check("P7 Prop 3.2: mass-source column b and pressure row c' satisfy l^T b != 0, c' n != 0; bordered Jacobian regular",
      abs(lnull @ b) > 1e-6 * np.linalg.norm(b) and abs(crow @ rnull) > 1e-6 * np.linalg.norm(crow) and svb[-1] > 1e-9 * svb[0],
      f"|l^T b|/|b| = {abs(lnull @ b) / np.linalg.norm(b):.2e}, |c' n|/|c'| = {abs(crow @ rnull) / np.linalg.norm(crow):.2e}, "
      f"scaled condition number {svb[0] / svb[-1]:.2e}")
check("P8 Prop 3.2: the multiplier of the mass source vanishes at the root",
      abs(lam) < 1e-10, f"lambda = {lam:.1e}")
syo = System(lp, border='open')
xo, io = ptc(syo, syo.pack(rest))
Jo = jacobian(syo.H, xo)
svo = np.linalg.svd(Jo * syo.magnitudes(xo)[None, :] / (np.abs(Jo) @ syo.magnitudes(xo))[:, None], compute_uv=False)
check("P9 Prop 3.1: with a connection to a reservoir (pressure boundary) the steady Jacobian is regular",
      io['flag'] == 'certified' and svo[-1] > 1e-9 * svo[0], f"{io['steps']} pseudo-steps, scaled condition number {svo[0] / svo[-1]:.2e}")

# ---------------------------------------------------------------- Prop 3.4: rest state, pure-advection modes
dims = []
for (K, N) in [(6, 1), (6, 2), (8, 3)]:
    l0 = Loop(K=K, N=N, g=0.0, pump_head=0.0, heat=0.0, cf=0.0)
    l0.theta0 = np.zeros(3)
    s0 = System(l0, border=None)
    sv0 = np.linalg.svd(jacobian(s0.H, s0.pack(l0.rest_state())), compute_uv=False)
    dims.append((K, N, int(np.sum(sv0 < 1e-12 * sv0[0])), float(sv0[sv0 >= 1e-12 * sv0[0]][-1] / sv0[0])))
check("P10 Prop 3.4: at rest (no sources) the kernel of the steady Jacobian has dimension K N + 2",
      all(d[2] == d[0] * d[1] + 2 and d[3] > 1e-6 for d in dims), "; ".join(f"K={d[0]}, N={d[1]}: {d[2]}" for d in dims))

# ---------------------------------------------------------------- Prop 4.1: D17 pseudo-mass
worst_norm, worst_rho, worst_dd, worst_neu = 0.0, 0.0, np.inf, 0.0
cases = [(syc, w, 'closed, root'), (syc, rest, 'closed, rest'), (sy, xr, 'bordered, root'), (sy, x0, 'bordered, rest')]
for s_, x_, name in cases:
    J_ = jacobian(s_.H, x_)
    U_ = s_.magnitudes(x_)
    T_ = np.abs(J_) @ U_
    Jh = J_ * U_[None, :] / T_[:, None]                    # M^-1 U^-1 J U with M = T/U
    worst_norm = max(worst_norm, abs(np.linalg.norm(Jh, np.inf) - 1.0))
    worst_rho = max(worst_rho, np.max(np.abs(np.linalg.eigvals(Jh))))
    for dtau in (0.1, 0.5, 0.9):
        A = np.eye(len(U_)) / dtau + Jh
        offd = np.sum(np.abs(A), axis=1) - np.abs(np.diag(A))
        worst_dd = min(worst_dd, np.min(np.abs(np.diag(A)) - offd))
        worst_neu = max(worst_neu, np.linalg.norm(np.linalg.inv(A), np.inf) / (dtau / (1.0 - dtau)))
check("P11 Prop 4.1(a): ||M^-1 U^-1 J U||_inf = 1 and spectral radius of M^-1 J <= 1",
      worst_norm < 1e-12 and worst_rho <= 1.0 + 1e-12, f"4 cases incl. the singular closed loop: | ||.|| - 1 | = {worst_norm:.1e}, rho = {worst_rho:.4f}")
check("P12 Prop 4.1(b): for dtau < 1 the shifted matrix is strictly diagonally dominant, ||inverse|| <= dtau/(1-dtau)",
      worst_dd > 0 and worst_neu <= 1.0 + 1e-12, f"dtau = 0.1, 0.5, 0.9: min dominance margin {worst_dd:.2e}, max ratio to the bound {worst_neu:.3f}")

# ---------------------------------------------------------------- Prop 4.4: Theta = O(dtau^2)
ok0, rho0, F0, J0, U0, T0 = steady_test(sy, x0)
S0 = np.abs(F0).max() * np.ones_like(F0)
ths, dts = [], [2.0 ** -k for k in range(2, 8)]
for dtau in dts:
    sh = (T0 / U0) / dtau
    dx = np.linalg.solve(J0 + np.diag(sh), -F0)
    ths.append(np.linalg.norm(sy.H(x0 + dx) - F0 - J0 @ dx) / np.linalg.norm(F0))
order = np.polyfit(np.log(dts), np.log(ths), 1)[0]
check("P13 Prop 4.4: the linearization defect Theta of the first correction is O(dtau^2)",
      1.9 < order < 2.1, f"observed order {order:.3f} for dtau = 1/4 .. 1/128 at the rest state; Theta(1/2) = {info['theta'][0]:.1e}")

# ---------------------------------------------------------------- step rules compared, mesh independence
counts = []
for (K, N) in [(8, 2), (32, 3), (16, 5)]:
    l1 = Loop(K=K, N=N)
    register(l1)
    s1 = System(l1, border='lam')
    x1, i1 = ptc(s1, s1.pack(l1.rest_state()))
    counts.append((K, N, i1['steps'], i1['newton'], i1['flag'], i1['rejected']))
register(lp)
check("P14 the number of pseudo-steps does not grow with the resolution (numerical)",
      all(c_[4] == 'certified' and c_[2] <= 1.5 * info['steps'] for c_ in counts),
      f"K=16,N=3: {info['steps']} steps; " + "; ".join(f"K={c_[0]},N={c_[1]}: {c_[2]} steps, {c_[3]} Newton" for c_ in counts))
xs_, iser = ptc(sy, x0, rule='ser', max_steps=200)
check("P15 switched evolution relaxation from the same start stalls in the start-up phase (numerical)",
      iser['flag'] != 'certified' and max(iser['dtau']) < 10.0,
      f"after 200 pseudo-steps: max|G/T| = {iser['rho'][-1]:.1e} (start {iser['rho'][0]:.1e}), dtau between "
      f"{min(iser['dtau']):.2f} and {max(iser['dtau']):.2f}")

# ---------------------------------------------------------------- Section 7: natural circulation, low Mach
rows = []
for q in (1.0, 1e-2, 1e-4, 1e-5):
    ln = Loop(pump_head=0.0, heat=0.012 * q)
    register(ln)
    sn = System(ln, border='lam')
    xn, inn = ptc(sn, sn.pack(ln.rest_state()))
    wn = sn.split(xn)[0]
    flux = np.array([ln.face_mass_flux(wn, e) for e in range(ln.K)])
    trace = np.array([ln.at_face(wn, e)[1] for e in range(ln.K)])
    Jn = jacobian(sn.H, xn)
    Un = sn.magnitudes(xn)
    svn = np.linalg.svd(Jn * Un[None, :] / (np.abs(Jn) @ Un)[:, None], compute_uv=False)
    Tmass = np.max((np.abs(Jn) @ Un)[:ln.nf].reshape(ln.K, 3, ln.n1)[:, 0, :])
    rows.append(dict(q=q, flag=inn['flag'], steps=inn['steps'], m=flux.mean(), mach=flux.mean() / np.sqrt(GAMMA),
                     flux_abs=np.ptp(flux), flux_bound=ln.K * ln.ds * ln.n1 * GAMMA_N * Tmass,
                     flux_spread=np.ptp(flux) / abs(flux.mean()), trace_spread=np.ptp(trace) / abs(flux.mean()),
                     cond=svn[0] / svn[-1]))
register(lp)
check("P16 natural circulation (pump off) from rest: certified steady states down to Mach 1e-5",
      all(r['flag'] == 'certified' for r in rows),
      "; ".join(f"heat x{r['q']:g}: Mach {r['mach']:.1e}, {r['steps']} steps" for r in rows))
check("P17 Remark 7.3: the numerical mass flux is uniform around the loop; the trace of m is not",
      all(r['flux_abs'] <= r['flux_bound'] for r in rows) and rows[-1]['trace_spread'] > 1e3 * rows[-1]['flux_spread'],
      "; ".join(f"Mach {r['mach']:.1e}: relative flux spread {r['flux_spread']:.1e} (absolute {r['flux_abs']:.1e} <= "
                f"K ds (N+1) gamma_n T = {r['flux_bound']:.1e}), trace spread {r['trace_spread']:.1e}" for r in rows))
slope = np.polyfit(np.log([r['mach'] for r in rows]), np.log([r['cond'] for r in rows]), 1)[0]
check("P18 Prop 7.1: the scaled condition number of the steady Jacobian grows as the Mach number falls",
      -1.3 < slope < -0.5, "; ".join(f"Mach {r['mach']:.1e}: {r['cond']:.1e}" for r in rows) + f"; fitted exponent {slope:.2f}")
check("P19 Prop 7.2: round-off floor gamma_n / M^2 of the dynamic pressure in a certified state",
      GAMMA_N / rows[-1]['mach'] ** 2 < 1e-2, f"gamma_n = {GAMMA_N:.1e}; gamma_n/M^2 = "
      + ", ".join(f"{GAMMA_N / r['mach'] ** 2:.1e}" for r in rows) + f"; one default solve permits {FNORMTOL:.1e} of the start residual")

finish()
