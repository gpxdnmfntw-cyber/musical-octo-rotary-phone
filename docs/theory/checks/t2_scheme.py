"""T2 Remark 9.6 / Prop. 9.5 (review item B2): what the full first-order fluctuation preserves.

D^{+-} = 1/2[Delta f + int B(Psi) Psi'] +- 1/2 Q_w(wbar) Phi(Jw(wbar)) Delta w   (primitive linear path)
with Phi(0) = 0: 'absJ' (|Jw|, Roe-type) and 'poly' (Jw^2/s, no eigen-decomposition), against Rusanov
(1/2 s_max Delta q).  One explicit step, CFL nu = u dt/dx, on cells [L, L, R, R].
"""
import numpy as np
from t2_model import NPhaseBN, PrimNumpy, Report, MGP_COLD, SG_PARAMS
from t2_fv import Scheme

rep = Report("t2_scheme")


def setup(n, eos):
    P = PrimNumpy(NPhaseBN(n, "C1", eos))
    sc = [1.0] * (n - 1)
    for r in (700, 40, 60)[:n]:
        sc += [r, 10.0, 1e7]
    return P, Scheme(P, np.array(sc + [1.0]))


def ip(n, k):
    return n - 1 + 3 * k + 2


def iu(n, k):
    return n - 1 + 3 * k + 1


def qchange(P, W1, W0):
    """max over cells and components of |q1 - q0| / (component scale); momentum scaled by mass * 10 m/s."""
    Q1 = np.array([P.q(w) for w in W1]); Q0 = np.array([P.q(w) for w in W0])
    sc = np.max(np.abs(Q0), axis=0)
    n = P.n
    for k in range(n):
        sc[n - 1 + 3 * k + 1] = 10.0 * sc[n - 1 + 3 * k]
    return np.max(np.abs(Q1 - Q0) / sc)


KINDS = ("absJ", "poly", "rusanov")

# ------------------------------------------------------------------ (a) rest states with alpha, rho, A jumps
print("== (a) rest state: u = 0, uniform p, jumps of alpha, rho_k and A")
for n, eos in ((2, "sg"), (2, "nasg"), (2, "mgp"), (3, "sg"), (3, "mgp")):
    P, S = setup(n, eos)
    al_L, al_R = ([0.3], [0.7]) if n == 2 else ([0.3, 0.2], [0.5, 0.1])
    wL = P.state(al_L, [700, 40, 60][:n], [0] * n, [7e6] * n, 1.0)
    wR = P.state(al_R, [600, 30, 50][:n], [0] * n, [7e6] * n, 1.5)
    W0 = [wL, wL, wR, wR]
    for kind in KINDS:
        W1 = S.step(W0, 1e-6, 0.01, kind)
        dq = qchange(P, W1, W0)
        dp = max(abs(w[ip(n, k)] - 7e6) / 7e6 for w in W1 for k in range(n))
        print(f"  n={n} {eos:4s} {kind:7s}: max rel. change of q {dq:.1e}, of p {dp:.1e}")
        if kind == "rusanov":
            rep.check(dq > 1e-4 and dp > 1e-3, f"n={n} {eos}: Rusanov does NOT preserve the rest state "
                                               f"(smears alpha/rho/A, p changes by {dp:.1e})")
        else:
            rep.check(dq < 1e-13 and dp < 1e-13, f"n={n} {eos}: Phi={kind} (Phi(0)=0) preserves the rest state exactly")

# ------------------------------------------------------------------ A is never diffused
print("== A-row of the dissipation")
rng = np.random.default_rng(3)
P, S = setup(3, "sg")
okA, rusA = True, 0.0
for it in range(5):
    wL = P.state(list(rng.dirichlet([2, 2, 2])[1:]), [700 * rng.uniform(.9, 1.1), 40, 60],
                 list(rng.uniform(-5, 5, 3)), list(7e6 * rng.uniform(.95, 1.05, 3)), rng.uniform(.5, 2))
    wR = P.state(list(rng.dirichlet([2, 2, 2])[1:]), [650, 35 * rng.uniform(.9, 1.1), 55],
                 list(rng.uniform(-5, 5, 3)), list(7e6 * rng.uniform(.95, 1.05, 3)), rng.uniform(.5, 2))
    for kind in ("absJ", "poly"):
        Dm, Dp = S.fluct(wL, wR, kind)
        okA &= abs(Dp[-1] - Dm[-1]) < 1e-14
    Dm, Dp = S.fluct(wL, wR, "rusanov")
    rusA = max(rusA, abs(Dp[-1] - Dm[-1]))
rep.check(okA, "Phi(Jw) has a zero A-row (Jw has one): A is never diffused")
rep.check(rusA > 1e-3, f"Rusanov diffuses A unless masked (|dissipation in A-row| = {rusA:.2e})")

# ------------------------------------------------------------------ (b) moving contacts, uniform u, p
print("== (b) moving contacts with uniform u, p (nu = 0.5)")
u, nu, dx = 10.0, 0.5, 0.01
dt = nu * dx / u
for n, eos in ((2, "sg"), (2, "nasg"), (2, "mgp"), (3, "mgp")):
    P, S = setup(n, eos)
    rhoL, rhoR = [700, 40, 60][:n], [500, 30, 50][:n]
    aL = [0.3] if n == 2 else [0.3, 0.2]
    aR = [0.6] if n == 2 else [0.4, 0.4]
    cases = {"alpha-only": (aL, aR, rhoL, rhoL), "density-only": (aL, aL, rhoL, rhoR)}
    for cname, (a_l, a_r, r_l, r_r) in cases.items():
        wL = P.state(a_l, r_l, [u] * n, [7e6] * n)
        wR = P.state(a_r, r_r, [u] * n, [7e6] * n)
        W0 = [wL, wL, wR, wR]
        for kind in KINDS:
            W1 = S.step(W0, dt, dx, kind)
            dp = [max(abs(w[ip(n, k)] - 7e6) for w in W1) for k in range(n)]
            du = max(abs(w[iu(n, k)] - u) for w in W1 for k in range(n))
            exact = max(dp) / 7e6 < 1e-11 and du < 1e-10
            line = f"  n={n} {eos:4s} {cname:12s} {kind:7s}: max|dp_k| = " + ", ".join(f"{x:.2e}" for x in dp) + f" Pa, max|du| {du:.1e}"
            print(line)
            if kind == "rusanov":
                continue
            if cname == "alpha-only" or eos in ("sg", "nasg"):
                rep.check(exact, f"n={n} {eos} {cname} contact, Phi={kind}: p and u preserved exactly")
            elif kind == "absJ":
                # Prop. 9.5(c): first cell downstream, error 1/2 nu(1-nu) (d^2(rho e)/d rho^2)_p (d p/d(rho e))_rho Drho^2
                g = SG_PARAMS[P.M.sgnames[0]][0]
                errs = []
                for k in range(n):
                    K, _ = MGP_COLD.get(P.M.sgnames[k], (0, 0))
                    est = -K * nu * (1 - nu) * (rhoR[k] - rhoL[k])**2
                    got = W1[2][ip(n, k)] - 7e6
                    errs.append(abs(got - est) / max(abs(est), 1.0))
                rep.check(max(errs) < 1e-6 and max(dp) > 1e3,
                          f"n={n} {eos} density contact, Phi=|Jw|: unavoidable drift = -K nu(1-nu) Drho^2 per phase "
                          f"(estimate matched to {max(errs):.1e})")
        if eos == "mgp" and cname == "density-only":
            W1r = S.step(W0, dt, dx, "rusanov")
            W1a = S.step(W0, dt, dx, "absJ")
            er = max(abs(w[ip(n, 0)] - 7e6) for w in W1r)
            ea = max(abs(w[ip(n, 0)] - 7e6) for w in W1a)
            rep.check(er > 100 * ea, f"n={n} mgp density contact: Rusanov drift {er:.1e} Pa >> |Jw| drift {ea:.1e} Pa")

# ------------------------------------------------------------------ (b') zero-slip u_I-contact with p_1 != p_g
print("== (b') zero-slip contact with gas-liquid pressure disequilibrium (stiffened gas)")
for n in (2, 3):
    P, S = setup(n, "sg")
    aL = [0.3] if n == 2 else [0.3, 0.2]
    aR = [0.6] if n == 2 else [0.4, 0.4]
    pg = [7.0e6, 7.2e6, 6.9e6][1:n]
    p1L = 7.5e6
    a1L, a1R = 1 - sum(aL), 1 - sum(aR)
    # Prop. 5.5(b): alpha_1 p_1 + sum_G p_k alpha_k invariant, gas pressures invariant
    p1R = (a1L * p1L + sum(pk * (al - ar) for pk, al, ar in zip(pg, aL, aR))) / a1R
    wL = P.state(aL, [700, 40, 60][:n], [u] * n, [p1L] + pg)
    wR = P.state(aR, [650, 35, 55][:n], [u] * n, [p1R] + pg)
    W0 = [wL, wL, wR, wR]
    W1 = S.step(W0, dt, dx, "absJ")

    def inv(w):
        a = [1 - sum(w[:n - 1])] + list(w[:n - 1])
        return sum(a[k] * w[ip(n, k)] for k in range(n))
    di = max(abs(inv(w) - inv(wL)) for w in W1) / inv(wL)
    dg = max(abs(w[ip(n, k)] - pg[k - 1]) / pg[k - 1] for w in W1 for k in range(1, n))
    du = max(abs(w[iu(n, k)] - u) for w in W1 for k in range(n))
    print(f"  n={n}: p1 {p1L:.3e} -> {p1R:.3e}; after one step: |d(sum alpha p)| {di:.1e}, |d p_gas| {dg:.1e}, |du| {du:.1e}")
    rep.check(di < 1e-12 and dg < 1e-13 and du < 1e-10,
              f"n={n}: Phi=|Jw| keeps the contact invariants (u, gas p, sum alpha_k p_k) exactly")

rep.finish()
