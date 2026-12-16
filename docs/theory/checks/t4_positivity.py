#!/usr/bin/env python3
"""T4 check 4: positivity of n, C_i under upwind time-DG.

  (a) N=0 (implicit Euler): (I - hA)^{-1} >= 0 elementwise  <=>  h*mu(A) < 1   (A Metzler, mu = spectral abscissa);
  (b) N>=1: scram scans -- slab-end / slab-interior negativity of n for large negative reactivity steps;
  (c) explicit 2x2 Metzler counterexample for N=2 (R_{2,3} is not monotone on (-inf,0]);
  (d) a-posteriori detection (Bernstein lower bound) + remedies: slab bisection / degree reduction;
  (e) logarithmic-variable transform: positive by construction but inaccurate in the stiff scram (negative result).
Six-group data: illustrative Keepin-type U-235 set (test only).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from math import comb
import mpmath as mp
from t4_lib import *

ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")


def pke_matrix(rho, Lam):
    A = np.zeros((7, 7))
    A[0, 0] = (rho - BETA) / Lam
    A[0, 1:] = LAM_I / Lam
    A[1:, 0] = BETA_I
    A[1:, 1:] = -np.diag(LAM_I)
    return A


# ------------------------------------------------------------- (a) implicit Euler positivity
rng = np.random.default_rng(1)
agree, tot = 0, 0
for _ in range(600):
    Lam = 10 ** rng.uniform(-6, -3.5)
    rho = rng.uniform(-0.02, 0.012)
    A = pke_matrix(rho, Lam)
    mu = np.max(np.linalg.eigvals(A).real)
    h = 10 ** rng.uniform(-4, 1)
    if abs(h * mu - 1) < 1e-3:
        continue
    Minv = np.linalg.inv(np.eye(7) - h * A)
    nonneg = Minv.min() > -1e-12 * abs(Minv).max()
    tot += 1
    agree += (nonneg == (h * mu < 1))
report("N=0: (I-hA)^-1 >= 0  iff  h*mu(A) < 1  (random PKE matrices)", agree == tot, f"({agree}/{tot} agree)")

# ------------------------------------------------------------- (b) scram scans
Lam = 2e-5
u0 = pke_equilibrium()
sg = np.linspace(0, 1, 801)


def slab_min(N, rb, h, var="radau"):
    rho = rb * BETA
    f = pke_rhs_factory(Lam, lambda t, u: rho)
    s = SlabDG(N, var)
    U = s.solve_slab(0, h, f, u0)
    vals = s.evaluate(U, sg)[:, 0] if N > 0 else U[:, 0]
    return vals.min() / u0[0], vals[-1] / u0[0]


hs_scan = np.logspace(-5, 0, 26)
for N in (0, 1, 2, 3):
    m = min(slab_min(N, -5.0, h)[0] for h in hs_scan)
    report(f"scram rho=-5 beta (-3250 pcm): n>=0 over slab for all h in [1e-5,1], N={N}", m >= 0, f"(min {m:.3f})")
m0 = min(slab_min(0, -30.0, h)[0] for h in np.logspace(-6, 0, 40))
report("N=0, rho=-30 beta: n>0 for all h", m0 > 0, f"(min {m0:.3e})")
mn, en = slab_min(1, -15.0, 1e-3)
report("N=1, rho=-15 beta, h=1 ms: slab-end n < 0", en < 0, f"(n_end/n0 = {en:.4f})")
mn, en = slab_min(2, -20.0, 1e-3)
report("N=2, rho=-20 beta, h=1 ms: n_end > 0 but slab-interior minimum < 0", en > 0 and mn < 0, f"(end {en:.4f}, min {mn:.4f})")
mn, en = slab_min(3, -30.0, 2e-3)
report("N=3, rho=-30 beta, h=2 ms: slab-interior minimum < 0", mn < 0, f"(min {mn:.4f})")

# ------------------------------------------------------------- (c) Metzler counterexample N=2
def R23(z):
    return (1 + 0.4 * z + 0.05 * z ** 2) / (1 - 0.6 * z + 0.15 * z ** 2 - z ** 3 / 60.0)


zs = -np.logspace(-2, 3, 4000)
Rv = R23(zs)
# find z1 > z2 (both negative) with negative divided difference
best = None
for i in range(0, len(zs) - 1, 7):
    for j in range(i + 1, len(zs), 7):
        dd = (Rv[i] - Rv[j]) / (zs[i] - zs[j])
        if best is None or dd < best[0]:
            best = (dd, zs[i], zs[j])
dd, z1, z2 = best
a, c, b = -z1, -z2, 1.0  # h = 1
A2 = np.array([[-a, 0.0], [b, -c]])
s = SlabDG(2, "radau")
U = s.solve_slab(0, 1.0, lambda t, u: A2 @ u, np.array([1.0, 0.0]))
u_end = s.evaluate(U, 1.0)[0]
report("2x2 Metzler counterexample for N=2: u_2(t_{n+1}) < 0 starting from (1,0)", u_end[1] < 0 and abs(u_end[1] - b * dd) < 1e-10,
       f"(z1={z1:.2f}, z2={z2:.2f}, u_end={u_end[1]:.3e}, b*divided difference={b*dd:.3e})")


# ------------------------------------------------------------- (d) detection and remedies
def bernstein_min(vals_nodes, nodes):
    """Lower bound of polynomial (given by nodal values on `nodes`) on [0,1] via Bernstein coefficients."""
    N = len(nodes) - 1
    V = np.vander(nodes, N + 1, increasing=True)
    a = np.linalg.solve(V, vals_nodes)  # monomial coefficients in s
    b = [sum(comb(k, j) / comb(N, j) * a[j] for j in range(k + 1)) for k in range(N + 1)]
    return min(b)


s2 = SlabDG(2, "radau")
rho = -20 * BETA
f = pke_rhs_factory(Lam, lambda t, u: rho)
U = s2.solve_slab(0, 1e-3, f, u0)
true_min = s2.evaluate(U, sg)[:, 0].min()
bmin = bernstein_min(U[:, 0], s2.nodes)
report("Bernstein lower bound <= true slab minimum (detects the interior negativity)", bmin <= true_min + 1e-12 and bmin < 0,
       f"(bound {bmin:.4f}, true min {true_min:.4f})")


def march_limited(N, f, u, t0, h, depth=0, maxdepth=12, stats=None):
    """accept slab if Bernstein bound of n and d_i >= 0, else bisect (halve h)."""
    s = SlabDG(N, "radau")
    U = s.solve_slab(t0, h, f, u)
    ok = all(bernstein_min(U[:, k], s.nodes) >= -1e-14 * max(1, abs(u).max()) for k in range(U.shape[1]))
    if ok or depth >= maxdepth:
        if stats is not None:
            stats["slabs"] += 1
        return s.evaluate(U, 1.0)[0]
    u1 = march_limited(N, f, u, t0, h / 2, depth + 1, maxdepth, stats)
    return march_limited(N, f, u1, t0 + h / 2, h / 2, depth + 1, maxdepth, stats)


import mpmath as mp
mp.mp.dps = 40


def exact(rho, T):
    A = mp.matrix(pke_matrix(rho, Lam).tolist())
    return np.array([float(x) for x in mp.expm(A * T) * mp.matrix(list(u0))])


for N, rb in ((1, -15.0), (2, -20.0)):
    rho = rb * BETA
    f = pke_rhs_factory(Lam, lambda t, u: rho)
    h = 1e-3
    st = {"slabs": 0}
    ul = march_limited(N, f, u0, 0.0, h, stats=st)
    ex = exact(rho, h)
    report(f"N={N}, rho={rb:.0f} beta: bisection limiter restores positivity (slabs used {st['slabs']})",
           ul.min() >= -1e-14 and abs(ul[0] / ex[0] - 1) < 0.1, f"(n_end {ul[0]:.4f}, exact {ex[0]:.4f})")

# false-alarm rate of the Bernstein certificate on benign scrams (rho = -1,-2,-5 beta, h in [1e-5,1])
for N in (1, 2, 3):
    fl = tot = 0
    for rb in (-1.0, -2.0, -5.0):
        for h in np.logspace(-5, 0, 26):
            fb = pke_rhs_factory(Lam, lambda t, u, r=rb * BETA: r)
            sN = SlabDG(N, "radau")
            UN = sN.solve_slab(0, h, fb, u0)
            tot += 1
            fl += min(bernstein_min(UN[:, k], sN.nodes) for k in range(7)) < 0
    print(f"   Bernstein certificate false alarms on truly positive slabs, N={N}: {fl}/{tot}")

# degree reduction N -> 0 alternative: positive but first-order accurate
rho = -15 * BETA
f = pke_rhs_factory(Lam, lambda t, u: rho)
s0 = SlabDG(0, "radau")
U0 = s0.solve_slab(0, 1e-3, f, u0)
ex = exact(rho, 1e-3)
print(f"   degree reduction to N=0 on the same slab: n_end = {U0[0,0]:.4f} (exact {ex[0]:.4f}) -> positive, but relative error {abs(U0[0,0]/ex[0]-1):.2f}")
report("degree reduction N->0 is positive but inaccurate at h ~ few prompt lifetimes (relative error > 0.5)",
       U0[0, 0] > 0 and abs(U0[0, 0] / ex[0] - 1) > 0.5)

# ------------------------------------------------------------- (e) log-variable transform
def logrhs(rho):
    def f(t, v):
        y, r = v[0], v[1:]
        yd = ((rho - BETA) + np.sum(LAM_I * r)) / Lam
        return np.concatenate([[yd], BETA_I - (LAM_I + yd) * r])
    return f


rho = -20 * BETA
v0 = np.concatenate([[0.0], BETA_I / LAM_I])
s = SlabDG(2, "radau")
U = s.solve_slab(0, 2e-3, logrhs(rho), v0)
n_end = np.exp(s.evaluate(U, 1.0)[0, 0])
ex = exact(rho, 2e-3)
report("log-variable DG(2): n=exp(y)>0 by construction but stiff scram is badly resolved (rel. error > 0.5)",
       n_end > 0 and abs(n_end / ex[0] - 1) > 0.5, f"(n_end {n_end:.2e}, exact {ex[0]:.4f})")

# ------------------------------------------------------------- (f) sign flip past the real pole (even N)
import sympy as sp
zz = sp.symbols("z")
from math import factorial as _F


def PQ(N):
    P = sum(sp.Rational(_F(2 * N + 1 - i) * _F(N), _F(2 * N + 1) * _F(i) * _F(N - i)) * zz ** i for i in range(N + 1))
    Q = sum(sp.Rational(_F(2 * N + 1 - i) * _F(N + 1), _F(2 * N + 1) * _F(i) * _F(N + 1 - i)) * (-zz) ** i for i in range(N + 2))
    return P, Q


for N in (0, 2, 4, 6):
    P, Q = PQ(N)
    pole = [float(r) for r in sp.Poly(Q, zz).nroots(n=30) if abs(sp.im(r)) < 1e-15 and sp.re(r) > 0]
    pN = pole[0]
    R = sp.lambdify(zz, P / Q)
    below = min(R(x * pN) for x in np.linspace(0.01, 0.99, 50))
    above = max(R(x * pN) for x in (1.01, 1.1, 1.5, 3.0, 10.0))
    report(f"N={N}: unique positive real pole p_N={pN:.4f}; R_N>0 on (0,p_N) and R_N<0 beyond (supercritical slab sign flip)",
           len(pole) == 1 and below > 0 and above < 0, f"(R(1.1 p_N) = {R(1.1 * pN):.2f})")
    # P has positive coefficients -> P>0 for z>0 ; Q<0 beyond the pole since leading coefficient (-1)^(N+1) < 0
    report(f"N={N}: P_N has positive coefficients (so sign R = -sign Q for z>0)", all(c > 0 for c in sp.Poly(P, zz).all_coeffs()))

# ------------------------------------------------------------- (g) exact rational witnesses R_N'(z0) < 0, z0 < 0
for N in range(1, 9):
    P, Q = PQ(N)
    dR = sp.together(sp.diff(P / Q, zz)) if N % 2 == 0 else sp.together(P / Q)   # odd N: R itself < 0 (k=0 witness)
    wit = None
    for k in range(1, 600):
        z0 = -sp.Rational(k, 8)
        v = dR.subs(zz, z0)
        if v < 0:
            wit = (z0, v)
            break
    report(f"N={N}: exact rational witness ({'R' if N % 2 else chr(82) + chr(39)}(z0)<0, z0<0) => R_N not absolutely monotone (Theorem 5.12)", wit is not None,
           f"(z0 = {wit[0]}, R' = {float(wit[1]):.3e})" if wit else "")

# ------------------------------------------------------------- (h) scale-relative detection and fast decay-heat groups
# group lam=1 s^-1 ... 10 s^-1 after a shutdown, geometric slabs 1e-2..1e8 s, N=1 (exact Galerkin)
lam_fast = np.array([10.0, 3.0, 1.0, 0.1, 1e-3, 1e-6, 1e-9])
a_fast = 0.01 * np.ones_like(lam_fast)
Hs0 = a_fast / lam_fast
t_grid = np.concatenate([[0.0], np.geomspace(1e-2, 1e8, 60)])
sN = SlabDG(1, "exact")
ends, slabs = sN.march(lambda t, H: -lam_fast * H, Hs0, t_grid)
flag_group = flag_total = flag_scaled = 0
for U in slabs:
    for k in range(len(lam_fast)):
        if bernstein_min(U[:, k], sN.nodes) < 0:
            flag_group += 1
            break
    tot = U.sum(axis=1)
    if bernstein_min(tot, sN.nodes) < 0:
        flag_total += 1
    # scale-relative: each group tested against tau * max over the slab of the TOTAL decay power
    scale = max(abs(tot).max(), 1e-300)
    if any(bernstein_min(U[:, k], sN.nodes) < -1e-3 * scale for k in range(len(lam_fast))):
        flag_scaled += 1
print(f"   fast decay-heat groups, N=1, 60 geometric slabs: slabs flagged by per-group sign test: {flag_group}; by total-power test: {flag_total}; "
      f"by per-group test with tolerance 1e-3 x total: {flag_scaled}")
report("per-group sign tests flag many slabs (h would collapse); total power / scale-relative tests flag none",
       flag_group > 5 and flag_total == 0 and flag_scaled == 0)

sys.exit(0 if ok_all else 1)
