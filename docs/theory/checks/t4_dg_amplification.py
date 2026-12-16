#!/usr/bin/env python3
"""T4 check 1: amplification factor of upwind time-DG(N) on y' = z y.

Verifies (Sections 5.1-5.3 of T4):
  (a) DG(N) with Chebyshev trial space, exact integration, equals the subdiagonal
      Pade approximant R_{N,N+1} of exp (symbolic, N = 0..6);
  (b) slab-end error R(z)-exp(z) = O(z^{2N+2});
  (c) L-stability: R(-inf)=0 and |R(iy)|<=1 (E-polynomial >= 0) for N <= 10;
  (d) Radau identity  w_i c_i omega'(c_i)^2 = omega(0)^2  (DG with right-Radau quadrature
      == Radau IIA) for N <= 8;
  (e) positivity of R on the negative axis: which N have P_N without negative zero;
      min of the slab polynomial u(t) over the slab; absolute monotonicity test.
Prints PASS/FAIL per item and exits nonzero on any failure.
"""
import sys
import numpy as np
import sympy as sp
import mpmath as mp

ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")


t, z = sp.symbols("t z")


def pade_sub(N):
    """R_{N,N+1}(z) = P(z)/Q(z); P_{kj}(z)=sum_i (k+j-i)! k!/((k+j)! i! (k-i)!) z^i, Q_{kj}(z)=P_{jk}(-z)."""
    k, j = N, N + 1

    def Pkj(k, j, x):
        return sum(sp.Rational(sp.factorial(k + j - i) * sp.factorial(k),
                               sp.factorial(k + j) * sp.factorial(i) * sp.factorial(k - i)) * x**i
                   for i in range(k + 1))
    return sp.simplify(Pkj(k, j, z)), sp.expand(Pkj(j, k, -z))


def dg_amplification(N):
    """Solve DG(N) on [0,1], u(0-)=1: int (u'-z u) v + (u(0)-1) v(0) = 0, v in P_N; return u(1)."""
    c = sp.symbols(f"c0:{N+1}")
    u = sum(c[k] * sp.chebyshevt(k, 2 * t - 1) for k in range(N + 1))
    eqs = []
    for m in range(N + 1):
        v = t**m
        e = sp.integrate(sp.expand((sp.diff(u, t) - z * u) * v), (t, 0, 1)) + (u.subs(t, 0) - 1) * v.subs(t, 0)
        eqs.append(sp.expand(e))
    sol = sp.solve(eqs, c, dict=True)[0]
    usol = u.subs(sol)
    return sp.simplify(usol.subs(t, 1)), sp.simplify(usol)


# (a),(b)
for N in range(0, 7):
    R, usol = dg_amplification(N)
    P, Q = pade_sub(N)
    same = sp.simplify(R - P / Q) == 0
    ser = sp.series(R - sp.exp(z), z, 0, 2 * N + 4).removeO()
    low = [sp.simplify(ser.coeff(z, k)) for k in range(2 * N + 2)]
    nxt = sp.simplify(ser.coeff(z, 2 * N + 2))
    report(f"DG({N}) == Pade R_{{{N},{N+1}}}", same)
    report(f"DG({N}) slab-end error O(z^{2*N+2})", all(x == 0 for x in low) and nxt != 0,
           f"(leading coeff {nxt})")

# error constant and stiff limit
for N in range(0, 7):
    R, _ = dg_amplification(N)
    Cn = sp.factorial(N) * sp.factorial(N + 1) / (sp.factorial(2 * N + 1) * sp.factorial(2 * N + 2)) * (-1) ** N
    ser = sp.series(R - sp.exp(z), z, 0, 2 * N + 3).removeO()
    report(f"N={N}: R-exp = (-1)^N N!(N+1)!/((2N+1)!(2N+2)!) z^(2N+2)+...", sp.simplify(ser.coeff(z, 2 * N + 2) - Cn) == 0)
    lim = sp.limit(z * R, z, sp.oo)
    report(f"N={N}: lim z R(z) = (-1)^(N+1) (N+1)", sp.simplify(lim - (-1) ** (N + 1) * (N + 1)) == 0, f"(= {lim})")

# real zeros of the denominator Q_{N+1}: slab matrix singular when h*omega equals a real pole (growing modes)
print("\nReal positive poles of R_{N,N+1} (growth rate times step size to avoid):")
for N in range(0, 8):
    _, Q = pade_sub(N)
    rr = sorted(float(sp.re(r)) for r in sp.Poly(Q, z).nroots(n=30) if abs(sp.im(r)) < 1e-12)
    print(f"  N={N}: real poles {['%.4f' % x for x in rr]}")
    report(f"N={N}: all real poles of R are positive", all(x > 0 for x in rr))

# (c) L-stability and A-stability via E-polynomial
for N in range(0, 11):
    P, Q = pade_sub(N)
    y = sp.symbols("y", real=True)
    E = sp.expand(sp.expand(Q.subs(z, sp.I * y) * Q.subs(z, -sp.I * y)) -
                  sp.expand(P.subs(z, sp.I * y) * P.subs(z, -sp.I * y)))
    E = sp.Poly(sp.simplify(E), y)
    coeffs = [sp.nsimplify(cc) for cc in E.all_coeffs()]
    # E(y) polynomial in y^2 with nonnegative coefficients  => |R(iy)|<=1
    nonneg = all(cc >= 0 for cc in coeffs)
    degP, degQ = sp.degree(P, z), sp.degree(Q, z)
    # also: poles of R in right half plane
    roots = sp.Poly(Q, z).nroots(n=30)
    pol_ok = all(sp.re(r) > 0 for r in roots)
    report(f"N={N}: A-stable (E>=0 coefficients, poles in Re z>0), L-stable (deg P<deg Q)",
           nonneg and pol_ok and degP < degQ)

# (d) Radau identity
mp.mp.dps = 40
for N in range(0, 9):
    # right Radau nodes on [0,1]: roots of P_{N+1}(2t-1)-P_N(2t-1) (Legendre), N+1 nodes incl. t=1
    s = sp.symbols("s")
    poly = sp.Poly(sp.legendre(N + 1, s) - sp.legendre(N, s), s)
    rts = sorted([mp.mpf(r) for r in [sp.re(x) for x in poly.nroots(n=40)]])
    cn = [(r + 1) / 2 for r in rts]
    omega = lambda x: mp.fprod([x - c for c in cn])
    domega = lambda x: mp.diff(omega, x)
    # weights: integrate Lagrange polys
    w = []
    for i, ci in enumerate(cn):
        li = lambda x, i=i, ci=ci: omega(x) / ((x - ci) * domega(ci)) if abs(x - ci) > mp.mpf(10) ** -30 else mp.mpf(1)
        w.append(mp.quad(li, [0, 1]))
    errs = [abs(w[i] * cn[i] * domega(cn[i]) ** 2 - omega(0) ** 2) for i in range(N + 1)]
    report(f"Radau identity N={N}", max(errs) < mp.mpf(10) ** -25, f"(max err {mp.nstr(max(errs), 3)})")

# (e) positivity of R on negative axis
print("\nPositivity of R_{N,N+1}(z), z<=0 (scalar decay), and slab polynomial minimum")
zs = -np.logspace(-3, 4, 4000)
summary = {}
for N in range(0, 9):
    P, Q = pade_sub(N)
    Pf = sp.lambdify(z, P, "numpy")
    Qf = sp.lambdify(z, Q, "numpy")
    Rv = Pf(zs) / Qf(zs)
    negreal = [r for r in sp.Poly(P, z).nroots(n=20) if abs(sp.im(r)) < 1e-12 and sp.re(r) < 0]
    # monotone increasing in z (decreasing in |z|)?
    mono = np.all(np.diff(Rv[::-1]) >= -1e-15)  # zs reversed: from -1e4 up to -1e-3
    # slab polynomial min over t for scaled decay
    _, usol = dg_amplification(N) if N <= 5 else (None, None)
    umin = None
    if usol is not None:
        uf = sp.lambdify((t, z), usol, "numpy")
        tt = np.linspace(0, 1, 201)
        zz = -np.logspace(-3, 4, 300)
        umin = min(np.min(uf(tt, zi)) for zi in zz)
    summary[N] = (len(negreal) == 0, float(Rv.min()), mono, umin)
    print(f"  N={N}: P_N has negative real zero: {len(negreal) > 0}; min_z R = {Rv.min(): .4f}; "
          f"R monotone on z<0: {mono}; min over slab of u/u0 = {umin}; negative zeros of P_N: {[round(float(sp.re(r)), 4) for r in negreal]}")
report("N=0 (implicit Euler): R>0 and slab-positive", summary[0][0] and summary[0][3] >= 0)
report("N=1: R changes sign for z<-3 (positivity lost)", not summary[1][0] and summary[1][1] < -0.05)
report("N=2: R>0 on z<0 (slab-end) but see slab-interior minimum above", summary[2][0])
if summary[2][3] is not None:
    print(f"  (info) N=2 interior min u/u0 = {summary[2][3]:.4f}")

# absolute monotonicity of R on (-inf,0]: need all derivatives >=0. Test N=2,3,4 up to derivative order 8
print("\nAbsolute monotonicity test (R^{(k)}(x)>=0 for x<=0):")
for N in range(1, 6):
    P, Q = pade_sub(N)
    Rz = P / Q
    found = None
    for k in range(1, 9):
        dk = sp.lambdify(z, sp.diff(Rz, z, k), "numpy")
        vals = dk(-np.logspace(-3, 3, 2000))
        if vals.min() < -1e-14 * max(1.0, abs(vals).max()):
            found = (k, float(vals.min()))
            break
    print(f"  N={N}: first derivative order with negative values: {found}")
    report(f"N={N}: R_{{N,N+1}} not absolutely monotone on (-inf,0] (=> no unconditional positivity for Metzler systems)",
           found is not None)

sys.exit(0 if ok_all else 1)
