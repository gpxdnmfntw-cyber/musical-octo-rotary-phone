"""T2 Sec. 2.7 / Remark 7.3 / Prop. 7.1(c): the trace-liquid singularity of C1 for n >= 3 (review item B1),
the fixed-carrier theorem (Prop. 2.7), the cost of the alternatives, and the trace-liquid lock (Def. 2.9).

Regression for the reviewer's probe: n = 3, stiffened gas, p2 - p3 = 1e5 Pa, d_s alpha_2 = -d_s alpha_3 = 1/m.
"""
import math
import sys
import numpy as np
import sympy as sp
import mpmath as mp
from t2_model import NPhaseBN, Numeric, PrimNumpy, Report, SG_PARAMS, nullspace, sg_state, dalton_G
from t2_fv import Scheme, Relax, GL3

rep = Report("t2_traceliquid")
np.set_printoptions(precision=3, linewidth=160)

P1 = PrimNumpy(NPhaseBN(3, "C1", "sg"))
P2 = PrimNumpy(NPhaseBN(3, "C2", "sg"))
IU = [3, 6, 9]          # u_k columns of w (n = 3)
IP = [4, 7, 10]         # p_k columns


def probe_state(P, a1, p=(7e6, 7.05e6, 6.95e6), u=(5.0, 5.0, 5.0)):
    a = (1 - a1) / 2
    return P.state([a, 1 - a1 - a], [700.0, 40.0, 60.0], list(u), list(p))


def dWdt(P, w, ws):
    return -P.Jw(w) @ ws


# ---------------------------------------------------------------- 1. reviewer probe: liquid acceleration ~ 1/alpha_1
print("== 1. probe: d_s alpha_2 = -d_s alpha_3 = 1, p2 - p3 = 1e5 Pa")
ws = np.zeros(12); ws[0] = 1.0; ws[1] = -1.0
acc1, acc2 = [], []
a1s = [1e-2, 1e-4, 1e-6, 1e-8]
for a1 in a1s:
    w = probe_state(P1, a1)
    d = dWdt(P1, w, ws)
    formula = -(w[7] - w[10]) * 1.0 / (a1 * w[2])        # -F_1/(alpha_1 rho_1), F_1 = (p2 - p3) d alpha_2
    acc1.append(d[3])
    dc2 = dWdt(P2, probe_state(P2, a1), ws)
    acc2.append(dc2[IU])
    print(f"  alpha_1={a1:.0e}  C1: du1/dt={d[3]: .3e} (formula {formula: .3e}), du2/dt={d[6]:.1e}, du3/dt={d[9]:.1e}"
          f" | C2: du/dt = {dc2[3]: .3e}, {dc2[6]: .3e}, {dc2[9]: .3e}")
    rep.check(abs(d[3] / formula - 1) < 1e-6 and abs(d[6]) < 1e-6 and abs(d[9]) < 1e-6,
              f"C1, alpha_1={a1:.0e}: liquid acceleration = -(p2-p3) d_s alpha_2/(alpha_1 rho_1), gases unaccelerated")
slope = math.log(abs(acc1[-1] / acc1[0])) / math.log(a1s[-1] / a1s[0])
rep.check(abs(slope + 1) < 1e-6, f"C1 liquid acceleration ~ alpha_1^-1 (log-log slope {slope:.6f})")
ratio = max(np.max(np.abs(acc2[-1])) / np.max(np.abs(acc2[1])), np.max(np.abs(acc2[1])) / np.max(np.abs(acc2[-1])))
rep.check(ratio < 1.02 and np.max(np.abs(acc2[-1])) < 1e4,
          f"C2: all accelerations bounded, independent of alpha_1 <= 1e-4 (max ratio {ratio:.4f}, max |du/dt| "
          f"{np.max(np.abs(acc2[-1])):.2e} m/s^2)")

# ---------------------------------------------------------------- 2. Prop. 7.1(c): trace-liquid u_I-eigenvector
print("== 2. trace-liquid u_I-eigenvector (C1): delta p_1 = -sum_G (p_k - p_1) delta alpha_k / alpha_1")
qn = []
for a1 in (1e-4, 1e-8):
    w = probe_state(P1, a1)
    r = np.zeros(12); r[0] = 1.0; r[1] = -1.0
    r[4] = -((w[7] - w[4]) * 1.0 + (w[10] - w[4]) * (-1.0)) / a1
    J = P1.Jw(w)
    sc = np.abs(w) + 1.0
    res = np.linalg.norm(((J - P1.uI(w) * np.eye(12)) @ r) / sc) / (np.linalg.norm(J) * np.linalg.norm(r / sc))
    rep.check(res < 1e-12, f"alpha_1={a1:.0e}: (Jw - u_I) r = 0 (rel. residual {res:.1e}); |delta p_1| = {abs(r[4]):.2e} Pa")
    qn.append(np.linalg.norm(P1.Qw(w) @ r))
rep.check(abs(qn[1] / qn[0] - 1) < 1e-3,
          f"the same eigenvector is bounded in conservative variables (|Q_w r| ratio {qn[1] / qn[0]:.6f})")

# ---------------------------------------------------------------- 3. jump form: no admissible contact
print("== 3. zero-slip u_I-contact, alpha_1 = 1e-8, Delta alpha_2 = -Delta alpha_3 = 0.8")
pinf1 = SG_PARAMS["water"][1]
a1, da = 1e-8, 0.8
for dpg, lab in ((1e5, "p2-p3 = 1e5 Pa"), (0.0, "locked, p2 = p3")):
    p1L = 7e6
    # Prop. 5.5(b): alpha_1 Delta p_1 = -Delta(alpha_2 p2 + alpha_3 p3) = -(p2 - p3) Delta alpha_2 (gas p invariant)
    dp1 = -dpg * da / a1
    adm = [p1L + s * dp1 + pinf1 > 0 for s in (1, -1)]
    print(f"  {lab}: Delta p_1 = {dp1: .2e} Pa; admissible for both orientations: {all(adm)}")
    if dpg:
        rep.check(not all(adm), "with gas-gas pressure imbalance one orientation has p_1 + p_inf,1 < 0 (no admissible contact)")
    else:
        rep.check(all(adm), "with gas-gas pressure equilibrium the contact is admissible (Delta p_1 = 0)")

# ---------------------------------------------------------------- 4. Prop. 2.7: EOS-free closures are fixed-carrier
print("== 4. EOS-free entropy-neutral closures (Prop. 2.7)")
n = 3
T = sp.symbols("T1:4", positive=True)
b = sp.symbols("b1:4")
th = sp.symbols("th1:4")
eqs = []
for k in range(n):
    expr = sp.expand(th[k] * sum(b[m] * T[m] for m in range(n)) - b[k] * T[k])
    eqs += [sp.Poly(expr, *T).coeff_monomial(T[m]) for m in range(n)]
eqs += [sum(b) - 1]
sols = sp.solve(eqs, list(b) + list(th), dict=True)
betas = sorted([tuple(s[x] for x in b) for s in sols])
print("  solutions beta:", betas)
rep.check(betas == [(0, 0, 1), (0, 1, 0), (1, 0, 0)],
          "theta_k sum beta_m T_m = beta_k T_k for all temperatures  <=>  beta = e_c (fixed carrier), n = 3")

# ---------------------------------------------------------------- 5. every fixed carrier is singular somewhere relevant
print("== 5. fixed carrier c: singular iff the carrier is trace and two other phases are out of p-equilibrium")
regimes = {
    # name: (alphas (a1,a2,a3) with eps for the trace phase, pressures, gradient d alpha_2, d alpha_3)
    "dry steam+N2 (liquid trace)": (lambda e: (e, (1 - e) / 2, (1 - e) / 2), (7e6, 7.05e6, 6.95e6), (1.0, -1.0), 0),
    "SIT water+N2 (steam trace)": (lambda e: ((1 - e) / 2, e, (1 - e) / 2), (7.05e6, 7e6, 6.95e6), (0.0, 1.0), 1),
    "water+steam (N2 trace)":     (lambda e: ((1 - e) / 2, (1 - e) / 2, e), (7.05e6, 6.95e6, 7e6), (1.0, 0.0), 2),
}
models = {c: PrimNumpy(NPhaseBN(3, c, "sg")) for c in ("Ck1", "Ck2", "Ck3", "C2")}
for name, (afun, ps, grad, trace) in regimes.items():
    for c, P in models.items():
        amax = []
        for eps in (1e-4, 1e-8):
            al = afun(eps)
            w = P.state([al[1], al[2]], [700.0, 40.0, 60.0], [5.0, 5.0, 5.0], list(ps))
            wsx = np.zeros(12); wsx[0], wsx[1] = grad
            amax.append(np.max(np.abs(dWdt(P, w, wsx)[IU])))
        growth = amax[1] / amax[0]
        singular = growth > 1e3
        expect = (c != "C2" and int(c[2:]) - 1 == trace)
        print(f"  {name:30s} {c:4s}: max|du/dt| {amax[0]:.2e} -> {amax[1]:.2e} (eps 1e-4 -> 1e-8)")
        rep.check(singular == expect, f"{name}, {c}: {'singular' if expect else 'bounded'} as the trace fraction -> 0")

# ---------------------------------------------------------------- 6. blending C1 with C2 loses linear degeneracy
print("== 6. a smooth C1/C2 blend (chi = a*/(alpha_1 + a*)) is not linearly degenerate (Prop. 5.4 does not apply)")
for clo, expect_ld in (("C2", True), ("Cblend", False)):
    Mo = NPhaseBN(3, clo, "sg")
    Nu = Numeric(Mo, extra={"uI": Mo.uI})
    W = sg_state(Mo, ["0.49", "0.49"], ["700", "40", "60"], ["1", "40", "25"], ["7e6", "7.05e6", "6.95e6"])
    J = Nu.J(W)
    uI = Nu.uI(W)
    null, sv = nullspace(J - uI * mp.eye(Mo.N), mp.mpf("1e-25") * mp.norm(J))
    g = Nu.grad_q("uI", W)
    ld = max(abs((g * r)[0]) / (mp.norm(g) * mp.norm(r)) for r in null)
    print(f"  {clo}: dim u_I-eigenspace {len(null)}, max |grad u_I . r| / (|grad||r|) = {mp.nstr(ld, 3)}")
    if expect_ld:
        rep.check(len(null) >= 2 and ld < mp.mpf("1e-30"), f"{clo}: u_I-field linearly degenerate")
    else:
        rep.check(len(null) >= 2 and ld > mp.mpf("1e-20"), f"{clo}: u_I-field NOT linearly degenerate at a state with slip"
                                                           f" (C2 value is at the 50-digit noise level)")

# ---------------------------------------------------------------- 7. cost of C2 in the path integral (#29)
print("== 7. C2 path integral: Gauss-Legendre points needed (a measurement of cost; the T2 discretisation uses closed forms / CGL, D15)")
P1x = PrimNumpy(NPhaseBN(3, "C1", "sg"))


def gl(nq):
    x, wgt = np.polynomial.legendre.leggauss(nq)
    return [(0.5 * (xi + 1), 0.5 * wi) for xi, wi in zip(x, wgt)]


def path_int(P, wL, wR, rule):
    dw = wR - wL
    return sum(g * (P.B(wL + t * dw) @ (P.Qw(wL + t * dw) @ dw)) for t, g in rule)


faces = {
    "bulk face (alpha_1 0.6 -> 0.3)": (P1x.state([0.2, 0.2], [700, 40, 60], [1, 3, 2], [7e6, 7.1e6, 6.9e6]),
                                       P1x.state([0.4, 0.3], [650, 35, 55], [2, 5, 1], [7.05e6, 7.0e6, 7.0e6])),
    "liquid-poor face (alpha_1 1e-6 -> 0.3)": (P1x.state([0.5, 0.5 - 1e-6], [700, 40, 60], [1, 3, 2], [7e6, 7.1e6, 6.9e6]),
                                               P1x.state([0.4, 0.3], [650, 35, 55], [2, 5, 1], [7.05e6, 7.0e6, 7.0e6])),
}
for name, (wL, wR) in faces.items():
    for lab, P, ok_n in (("C1", P1x, 2), ("C2", P2, None)):
        ref = path_int(P, wL, wR, gl(60))
        sc = np.abs(ref) + 1e-30
        need = None
        for nq in range(2, 41):
            err = np.max(np.abs(path_int(P, wL, wR, gl(nq)) - ref) / np.maximum(sc, np.max(np.abs(ref)) * 1e-12))
            if err < 1e-12:
                need = nq
                break
        print(f"  {name}, {lab}: points for 1e-12 relative: {need}")
        if lab == "C1":
            rep.check(need is not None and need <= 2, f"{name}: C1 path integral exact with {need} GL points (cubic)")
        else:
            rep.check(need is None or need > 3, f"{name}: C2 needs {need if need else '>40'} GL points "
                                                f"(and EOS temperatures at each), i.e. not quadrature-free")

# ---------------------------------------------------------------- 8. the trace-liquid mode: frozen-gradient spectrum
print("== 8. trace-liquid mode (zero-order operator at a composition front, |d_s alpha_2| = 1/0.15 m)")
M3 = NPhaseBN(3, "C1", "sg")
P = PrimNumpy(M3)
kP = {(0, 1): 3.3e-4, (0, 2): 3.3e-4, (1, 2): 7e-4}     # alpha-scaled base rates (Prop. 4.5)
kU = {(0, 1): 9e7, (0, 2): 9e7, (1, 2): 5e3}
LOCK = (1e-2, 1e-4)                                    # (alpha_star, tau_star)


def front_state(a1, p=1e6, Ts=500.0, Tn=300.0, u=1.0):
    a3 = (1 - a1) / 2
    return P.state([1 - a1 - a3, a3], [900.0, P.rho_from_pT(1, p, Ts), P.rho_from_pT(2, p, Tn)], [u, u, u], [p, p, p])


def zero_order_spectrum(a1, lock, g=1 / 0.15, base=True, p=1e6):
    w = front_state(a1, p=p)
    wsx = np.zeros(12); wsx[0] = g; wsx[1] = -g
    R = Relax(M3.sgnames, kP if base else {}, kU if base else {}, lock)

    def G(wv):
        return -P.Jw(wv) @ wsx + np.linalg.solve(P.Qw(wv), R.source(wv))
    L = np.zeros((12, 12))
    for j in range(12):
        h = 1e-6 * (min(w[j], a1) if j < 2 else max(abs(w[j]), 1e-3))
        wp = w.copy(); wp[j] += h
        wm = w.copy(); wm[j] -= h
        L[:, j] = (G(wp) - G(wm)) / (2 * h)
    ev = np.linalg.eigvals(L)
    a2, a3 = w[0], w[1]
    om = g * math.sqrt((P.c(1, w)**2 * w[5] / a2 + P.c(2, w)**2 * w[8] / a3) / (a1 * w[2]))
    return ev, om


ims = []
for a1 in (1e-6, 1e-7, 1e-8):
    ev, om = zero_order_spectrum(a1, None)
    evl, _ = zero_order_spectrum(a1, LOCK)
    mi, mil = np.max(np.abs(ev.imag)), np.max(np.abs(evl.imag))
    ims.append(mi)
    print(f"  alpha_1={a1:.0e}: no lock max|Im| = {mi:.3e} (omega_tl = {om:.3e}); lock: max|Im| = {mil:.2e},"
          f" max Re = {np.max(evl.real):.1e} (max|lambda| {np.max(np.abs(evl)):.1e})")
    rep.check(abs(mi / om - 1) < 1e-2, f"alpha_1={a1:.0e}: undamped oscillation at omega_tl = |d alpha| "
                                       f"sqrt(sum_G rho c^2/alpha / (alpha_1 rho_1)) without the lock")
    rep.check(mil < 1e-6 * om and np.max(evl.real) < 1e-10 * np.max(np.abs(evl)),
              f"alpha_1={a1:.0e}: with the lock the mode is non-oscillatory and damped")
sl = math.log(ims[-1] / ims[0]) / math.log(1e-8 / 1e-6)
rep.check(abs(sl + 0.5) < 1e-2, f"without the lock omega_tl ~ alpha_1^(-1/2) (slope {sl:.4f}): not bounded by any CFL")
# F3: scan of the trace-liquid branch with the lock alone (base relaxation off), and with base relaxation
om_star = zero_order_spectrum(LOCK[0], None)[1]
print(f"  omega_tl(alpha_star) = {om_star:.3e} s^-1, tau_star * omega_tl(alpha_star) = {LOCK[1] * om_star:.2f}")
scan = []
for a1 in np.logspace(math.log10(3e-4), math.log10(0.5), 40):
    ev, om = zero_order_spectrum(a1, LOCK, base=False)
    i = np.argmax(np.abs(ev.imag))
    scan.append((a1, abs(ev[i].imag), -ev[i].real / abs(ev[i]), om))
mx = max(x[1] for x in scan)
print(f"  lock only: max|Im| over alpha_1 in [3e-4, 0.5] = {mx:.3e} = {mx / om_star:.2f} omega_tl(alpha_star)")
rep.check(0.9 < mx / om_star < 1.1, "lock only: largest trace-liquid frequency ~ omega_tl(alpha_star) (reviewer: 0.97 at "
                                     "tau_star omega_tl = 0.5)")
rep.check(all(x[1] < 1e-6 * om_star for x in scan if x[0] <= 0.2 * LOCK[0]),
          "lock only: the mode is non-oscillatory for alpha_1 <= 0.2 alpha_star")
z2 = [x for x in scan if x[0] >= 2 * LOCK[0]]
print(f"  lock only: damping ratio at alpha_1 = {z2[0][0]:.3f}: {z2[0][2]:.3f}; for alpha_1 >= 5 alpha_star max "
      f"{max(x[2] for x in scan if x[0] >= 5 * LOCK[0]):.1e}; frequency/omega_tl(alpha_1) there "
      f"{min(x[1] / x[3] for x in scan if x[0] >= 5 * LOCK[0]):.3f}")
rep.check(z2[0][2] < 0.1 and max(x[2] for x in scan if x[0] >= 5 * LOCK[0]) < 1e-2,
          "lock only: for alpha_1 >= 2 alpha_star the lock adds almost no damping (zeta < 0.1; < 1e-2 beyond 5 alpha_star)")
worst_b, zeta_b = 0.0, 1.0
for a1 in np.logspace(math.log10(3e-4), math.log10(0.5), 25):
    ev, om = zero_order_spectrum(a1, LOCK)
    for lam in ev:
        if abs(lam.imag) > 1e-6 * om_star:
            worst_b = max(worst_b, abs(lam.imag)); zeta_b = min(zeta_b, -lam.real / abs(lam))
print(f"  with base liquid-gas relaxation: max|Im| = {worst_b:.3e} (earlier quoted 1.1e4), smallest damping ratio of any"
      f" oscillatory mode = {zeta_b:.3f}")
rep.check(zeta_b > 0.9, "with the base liquid-gas drag the trace-liquid mode is overdamped; the remaining complex pair"
                        " (the earlier 1.1e4 s^-1) is a relaxation mode with damping ratio > 0.9")
oms = [zero_order_spectrum(LOCK[0], None, p=pp)[1] for pp in (1e6, 7e6, 15e6)]
print("  omega_tl(alpha_star) at 1 / 7 / 15 MPa (steam 500 K, N2 300 K, rho_1 = 900): "
      + " / ".join(f"{o:.2e}" for o in oms) + " s^-1")
rep.check(oms[0] < oms[1] < oms[2], "omega_tl(alpha_star) grows with pressure: tau_star from (M4) at the highest pressure")
R = Relax(M3.sgnames, {}, {}, LOCK, alpha_min=1e-8)
rep.check(all(R.omega(a) > 0 for a in (-1e-3, -1e-8, 0.0, 1e-12)) and abs(R.omega(1e-3) / ((1e-2 / 1e-3) * math.exp(-0.1)) - 1) < 1e-9,
          "smooth floor (Def. 2.9): omega > 0 for alpha_1 <= 0 (no anti-relaxation), unchanged for alpha_1 >> alpha_min")

# ---------------------------------------------------------------- 9. lock normalisation and what it keeps
print("== 9. lock: pressure/velocity differences relax at omega(alpha_1)/tau_star; temperatures are kept")
R = Relax(M3.sgnames, {}, {}, LOCK)
for a1 in (1e-3, 1e-6):
    w = front_state(a1)
    w[10] += 10.0                    # p3 - p2 = 10 Pa
    w[9] += 1e-3                     # u3 - u2 = 1e-3 m/s
    Sw = np.linalg.solve(P.Qw(w), R.source(w))
    rate_p = -(Sw[10] - Sw[7]) / (w[10] - w[7])
    rate_u = -(Sw[9] - Sw[6]) / (w[9] - w[6])
    target = R.omega(a1) / LOCK[1]
    print(f"  alpha_1={a1:.0e}: d(p3-p2)/dt/(p3-p2) = -{rate_p:.4e}, d(u3-u2)/dt/(u3-u2) = -{rate_u:.4e},"
          f" omega/tau = {target:.4e}")
    rep.check(abs(rate_p / target - 1) < 1e-4 and abs(rate_u / target - 1) < 1e-4,
              f"alpha_1={a1:.0e}: lock rates equal omega(alpha_1)/tau_star (linearised)")
w = front_state(1e-6)
w[10] += 1e4
w1, it = R.implicit(P, w, 1e-5)
T2, T3 = P.T(1, w1), P.T(2, w1)
print(f"  one implicit step dt=1e-5 s: |p3-p2| 1e4 -> {abs(w1[10] - w1[7]):.2e} Pa, T2 = {T2:.1f} K, T3 = {T3:.1f} K")
rep.check(abs(w1[10] - w1[7]) < 1e4 / (R.omega(1e-6) / LOCK[1] * 1e-5) * 1.01 and abs(T2 - T3) > 150,
          "implicit lock step removes the imbalance; steam and N2 keep their own temperatures (no T lock)")

# ---------------------------------------------------------------- 10. N2 slug entering steam at alpha_1 = alpha_min
print("== 10. N2 slug front in steam at alpha_1 = 1e-6 (explicit hyperbolic step + implicit relaxation)")
S = Scheme(P, np.array([1, 1, 900, 1, 1e6, 5, 1, 1e6, 10, 1, 1e6, 1.0]))
Ncell, dx, x0 = 16, 0.05, 0.4


def slug(seed, atr=1e-6):
    Wl = []
    for i in range(Ncell):
        x = (i + 0.5) * dx
        h = 0.5 * (1 + math.tanh((x - x0) / (1.5 * dx)))
        a1 = 1e-6
        a3 = atr + (1 - a1 - 2 * atr) * h
        p = 1e6
        p3 = p + seed * (0.05 < h < 0.95)
        Wl.append(P.state([1 - a1 - a3, a3], [900.0, P.rho_from_pT(1, p, 500.0), P.rho_from_pT(2, p3, 300.0)],
                          [1.0, 1.0, 1.0], [p, p, p3]))
    return Wl


def run(seed, lock, nsteps):
    Rr = Relax(M3.sgnames, kP, kU, lock)
    Wl = slug(seed)
    W0 = [w.copy() for w in Wl]
    for st in range(nsteps):
        dt = 0.4 * dx / S.max_speed(Wl)
        Wl = [Rr.implicit(P, w, dt)[0] for w in Wl]
        Wl = S.step(Wl, dt, dx, "absJ")
        bad = [not np.all(np.isfinite(w)) or w[4] + pinf1 <= 0 for w in Wl]
        if any(bad):
            return st, Wl, W0, False
    return nsteps, Wl, W0, True


st, Wn, W0, ok = run(1.0, None, 30)
print(f"  no lock, 1 Pa seed: {'survived' if ok else 'inadmissible/NaN at step %d' % st}"
      f" (dt*omega_tl ~ {0.4 * dx / 1850 * zero_order_spectrum(1e-6, None)[1]:.1f})")
rep.check(not ok, "without the lock a 1 Pa gas-gas imbalance at the front destroys the trace liquid")
st, Wn, W0, ok = run(1.0, LOCK, 30)
slip = max(abs(w[3] - (w[0] * w[6] + w[1] * w[9]) / (w[0] + w[1])) for w in Wn)
dpg = max(abs(w[7] - w[10]) for w in Wn)
Tsep = (P.T(1, Wn[1]), P.T(2, Wn[-2]))
print(f"  lock, 1 Pa seed, 30 steps: admissible {ok}; max liquid slip {slip:.2e} m/s; max |p2-p3| {dpg:.2e} Pa;"
      f" bulk T steam/N2 = {Tsep[0]:.1f}/{Tsep[1]:.1f} K")
rep.check(ok and slip < 1e-3 and dpg < 1.0 and Tsep[0] - Tsep[1] > 150,
          "with the lock the slug front stays admissible, the liquid stays slaved, and the gases keep their own T")

# ---------------------------------------------------------------- 11. the same slug with Dalton forces (M5)
print("== 11. N2 slug (300 K) in steam (500 K), alpha_1 = 1e-6, residual gas 1e-2, Dalton forces on, lock + Maxwell-Stefan drag")
ATR, CFL = 1e-2, 0.4
D_MS = 4e-6       # steam-N2 binary diffusivity at ~1 MPa, 400-500 K (order of magnitude); rule (M1)-U: D <= eps c / g


def run_dalton(P, nsteps):
    Sd = Scheme(P, S.scale)
    Rr = Relax(M3.sgnames, kP, kU, LOCK, ms=D_MS)
    Wl = slug(0.0, ATR)
    for st in range(nsteps):
        dt = CFL * dx / Sd.max_speed(Wl)
        Wl = [Rr.implicit(P, w, dt)[0] for w in Wl]
        Wl = Sd.step(Wl, dt, dx, "absJ")
        if any(not np.all(np.isfinite(w)) or w[4] + pinf1 <= 0 or min(w[0], w[1], 1 - w[0] - w[1]) <= 0 for w in Wl):
            return st, Wl, False
    Wl = [Rr.implicit(P, w, dt)[0] for w in Wl]       # end on the relaxation sub-step
    return nsteps, Wl, True


res = {}
for name, form in (("pairwise", "pair"), ("liquid reaction (control)", "liquid")):
    Pd = PrimNumpy(M3, extra_G=dalton_G(M3, form, "T"))
    try:
        st, Wn, ok = run_dalton(Pd, 20)
    except RuntimeError:
        st, Wn, ok = -1, None, False
    if ok:
        ug = [(w[0] * w[5] * w[6] + w[1] * w[8] * w[9]) / (w[0] * w[5] + w[1] * w[8]) for w in Wn]
        sl1 = max(abs(w[3] - u) for w, u in zip(Wn, ug))
        sgg = max(abs(w[6] - w[9]) for w in Wn)
        cmin = min(min(Pd.c(1, w), Pd.c(2, w)) for w in Wn)
        res[name] = (True, sl1, sgg / cmin)
        print(f"  {name}: 20 steps admissible; max liquid slip {sl1:.2e} m/s; max gas-gas slip/c_g,min {sgg / cmin:.1e}")
    else:
        res[name] = (False, None, None)
        print(f"  {name}: inadmissible or relaxation failure at step {st}")
rep.check(res["pairwise"][0] and res["pairwise"][1] < 5.0 and res["pairwise"][2] < 0.1,
          "pairwise Dalton + lock + Maxwell-Stefan drag: admissible, liquid slip bounded (< 1% c_g; splitting error of "
          "the drag), gas-gas slip < 0.1 c_g,min")
ctl = res["liquid reaction (control)"]
rep.check((not ctl[0]) or ctl[1] > 1e2 * max(res["pairwise"][1], 1e-6),
          "control: the liquid reaction of the old form drives the trace liquid away from the gas")

rep.finish()
