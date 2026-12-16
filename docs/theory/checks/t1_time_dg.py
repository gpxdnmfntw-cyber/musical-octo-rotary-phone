"""T1 checks, Section 4: upwind DG in time.

Verifies:
  Prop 4.2  L_tau = d/dtau + l^- ev_{-1} invertible; slab-end amplification factor of
            dy/dt = lambda y equals the subdiagonal Pade approximant R_{N,N+1}(z), z = lambda dt,
            N = 1..6 (exact, SymPy); error constant of e^z - R
  Prop 4.3  A-stability (E-polynomial nonnegative, poles in Re z > 0), L-stability (deg P < deg Q)
  Prop 4.4  uniform in-slab order N+1: y(tau; z) - exp(z (1+tau)/2) = O(z^{N+1}) uniformly in tau
            (stage order N in the Hairer-Wanner convention, stage error O(h^{q+1}))
  Rem  4.6  slab-end order for nonlinear / time-dependent problems under
            (a) exact (Galerkin) integration, (b) CGL collocation (interpolation at N+1 CGL nodes),
            (c) padded CGL collocation (M+1 nodes, M = 2N) followed by L^2 projection (mpmath, 50 digits)
  Rem  4.7  stiff order reduction to N+1 (Prothero-Robinson) with exact integration (Pi_N) of the
            forcing; with CGL-collocated forcing (I_N) the slab-end value in the stiff limit is
            g(t^{n+1}) (tau = +1 is a CGL node) and the slab-end error is orders of magnitude smaller
"""
import sympy as sp
import mpmath as mp
from t1_common import check, finish

z, t = sp.symbols("z tau")


def lift_sym(N, side):
    x = sp.symbols("x")
    e = sum(sp.Rational(2 * j + 1, 2) * side**j * sp.legendre(j, x) for j in range(N + 1))
    # Chebyshev coefficients by exact interpolation-free solve: int l T_i = T_i(side)
    M = sp.Matrix(N + 1, N + 1, lambda i, j: sp.integrate(sp.chebyshevt(i, x) * sp.chebyshevt(j, x), (x, -1, 1)))
    rhs = sp.Matrix([sp.Integer(side) ** i for i in range(N + 1)])
    c = M.LUsolve(rhs)
    assert sp.expand(sum(c[j] * sp.chebyshevt(j, x) for j in range(N + 1)) - e) == 0
    return c


def dmat_sym(N):
    D = sp.zeros(N + 1, N + 1)
    for i in range(N + 1):
        ci = 2 if i == 0 else 1
        for j in range(i + 1, N + 1):
            if (i + j) % 2 == 1:
                D[i, j] = sp.Rational(2 * j, ci)
    return D


def pade_exp(k, j):
    P = sum(sp.factorial(k) * sp.factorial(k + j - i) / (sp.factorial(k + j) * sp.factorial(i) * sp.factorial(k - i)) * z**i
            for i in range(k + 1))
    Q = sum(sp.factorial(j) * sp.factorial(k + j - i) / (sp.factorial(k + j) * sp.factorial(i) * sp.factorial(j - i)) * (-z)**i
            for i in range(j + 1))
    return P, Q


print("== Props 4.2-4.4 (exact, N = 1..6)")
for N in range(1, 7):
    D = dmat_sym(N)
    lm = lift_sym(N, -1)
    alt = sp.Matrix([[(-1) ** j for j in range(N + 1)]])
    one = sp.Matrix([[1] * (N + 1)])
    Lt = D + lm * alt
    inv_ok = Lt.det() != 0
    P, Q = pade_exp(N, N + 1)
    # R(z) = 1^T (L_tau - z/2 I)^{-1} l^- is rational with deg num <= N, deg den <= N+1 (Cramer).
    # Two such rational functions that agree at 2N+3 distinct points coincide; compare exactly
    # (rational arithmetic) at 2N+3 rational points.
    pts = [sp.Rational(k, 3) - 7 for k in range(2 * N + 3)]
    is_pade = True
    for zz in pts:
        cz = (Lt - zz / 2 * sp.eye(N + 1)).LUsolve(lm)
        is_pade &= sp.simplify((one * cz)[0] - (P / Q).subs(z, zz)) == 0
    num, den = sp.Poly(P, z), sp.Poly(Q, z)
    check(f"N={N}: L_tau invertible, R(z) == R_(N,N+1)(z) at {len(pts)} points "
          f"(deg num {num.degree()}, deg den {den.degree()})", inv_ok and is_pade)
    ser = sp.series(sp.exp(z) - P / Q, z, 0, 2 * N + 3).removeO()
    lead = sp.Poly(ser, z)
    low = [lead.coeff_monomial(z**k) for k in range(2 * N + 2)]
    Cerr = lead.coeff_monomial(z ** (2 * N + 2))
    Cpred = (-1) ** (N + 1) * sp.factorial(N) * sp.factorial(N + 1) / (sp.factorial(2 * N + 1) * sp.factorial(2 * N + 2))
    check(f"N={N}: e^z - R = C z^(2N+2) + ..., C = {Cerr}", all(v == 0 for v in low) and sp.simplify(Cerr - Cpred) == 0)
    # A-stability: E(y) = |Q(iy)|^2 - |P(iy)|^2 >= 0 and poles in Re z > 0; L-stability: deg P < deg Q
    y = sp.symbols("y", real=True)
    E = sp.Poly(sp.expand(sp.Abs(Q.subs(z, sp.I * y)) ** 2 - sp.Abs(P.subs(z, sp.I * y)) ** 2).rewrite(sp.re), y)
    E = sp.Poly(sp.expand((Q.subs(z, sp.I * y) * Q.subs(z, -sp.I * y)) - (P.subs(z, sp.I * y) * P.subs(z, -sp.I * y))), y)
    E_ok = all(cf >= 0 for cf in E.all_coeffs())
    poles = sp.Poly(Q, z).nroots(n=30)
    pole_ok = all(sp.re(p) > 0 for p in poles)
    check(f"N={N}: A-stable (E(y) coeffs >= 0, min Re pole = {min(float(sp.re(p)) for p in poles):.3f}) and L-stable",
          E_ok and pole_ok and sp.Poly(P, z).degree() < sp.Poly(Q, z).degree())
    # stage order: expand y(tau; z) = sum_k z^k y_k. From (L_tau - z/2) y = l^- one gets
    # L_tau y_0 = l^-, L_tau y_k = y_{k-1}/2; compare with Y_k = ((1+tau)/2)^k / k!.
    xs = sp.symbols("xs")
    Linv = Lt.inv()
    yk = Linv * lm
    ok_so = True
    for k in range(0, N + 2):
        if k > 0:
            yk = Linv * yk / 2
        Yk = sp.expand(((1 + xs) / 2) ** k / sp.factorial(k))
        diff = sp.expand(sum(yk[j] * sp.chebyshevt(j, xs) for j in range(N + 1)) - Yk)
        if k <= N:
            ok_so &= diff == 0
        else:
            ok_so &= diff != 0
    check(f"N={N}: uniform in-slab order N+1 (y_k == Y_k for k <= N, y_(N+1) != Y_(N+1))", ok_so)

# ------------------------------------------------------------------ numerical order studies (mpmath)
mp.mp.dps = 50


def mp_setup(N):
    x = [mp.cos(mp.pi * k / N) for k in range(N + 1)]
    V = mp.matrix(N + 1, N + 1)
    for k in range(N + 1):
        for j in range(N + 1):
            V[k, j] = mp.chebyt(j, x[k])
    Ival = lambda n: mp.mpf(0) if n % 2 else mp.mpf(2) / (1 - n * n)
    M = mp.matrix(N + 1, N + 1)
    for i in range(N + 1):
        for j in range(N + 1):
            M[i, j] = (Ival(i + j) + Ival(abs(i - j))) / 2
    D = mp.matrix(N + 1, N + 1)
    for i in range(N + 1):
        for j in range(i + 1, N + 1):
            if (i + j) % 2:
                D[i, j] = mp.mpf(2 * j) / (2 if i == 0 else 1)
    lm = mp.lu_solve(M, mp.matrix([(-1) ** i for i in range(N + 1)]))
    Lt = D + lm * mp.matrix([[(-1) ** j for j in range(N + 1)]])
    return x, V, mp.inverse(V), M, Lt, lm


GQ = 40
gx, gw = mp.gauss_quadrature(GQ, "legendre") if hasattr(mp, "gauss_quadrature") else (None, None)
if gx is None:
    # Gauss-Legendre nodes via Newton on P_GQ
    gx, gw = [], []
    for k in range(1, GQ + 1):
        r = mp.cos(mp.pi * (k - mp.mpf(1) / 4) / (GQ + mp.mpf(1) / 2))
        for _ in range(100):
            p, dp = mp.legendre(GQ, r), mp.diff(lambda s: mp.legendre(GQ, s), r)
            dr = p / dp
            r -= dr
            if abs(dr) < mp.mpf(10) ** (-45):
                break
        dp = mp.diff(lambda s: mp.legendre(GQ, s), r)
        gx.append(r)
        gw.append(2 / ((1 - r * r) * dp * dp))


def proj_rows(N):
    """Pi_N g = M^{-1} [sum_q w_q T_i(x_q) g(x_q)]: returns (M^{-1} G^T W) as list-based matrix."""
    _, _, _, M, _, _ = mp_setup(N)
    G = mp.matrix(N + 1, GQ)
    for i in range(N + 1):
        for q in range(GQ):
            G[i, q] = mp.chebyt(i, gx[q]) * gw[q]
    return mp.lu_solve(M, G) if False else mp.inverse(M) * G


def solve_slab(N, mode, f, fy, t0, h, y0, Mpad=None, cache={}):
    key = (N, mode, Mpad)
    if key not in cache:
        x, V, W, M, Lt, lm = mp_setup(N)
        if mode == "galerkin":
            P = proj_rows(N)
            E = mp.matrix(GQ, N + 1)
            for q in range(GQ):
                for j in range(N + 1):
                    E[q, j] = mp.chebyt(j, gx[q])
            nodes = gx
        elif mode == "cgl":
            P, E, nodes = W, V, x
        elif mode == "padded":
            xp, Vp, Wp, Mp, _, _ = mp_setup(Mpad)
            # projection P_Mpad -> P_N (unweighted L^2): M_N^{-1} [int T_i T_j]_{i<=N, j<=Mpad}
            Ival = lambda n: mp.mpf(0) if n % 2 else mp.mpf(2) / (1 - n * n)
            G = mp.matrix(N + 1, Mpad + 1)
            for i in range(N + 1):
                for j in range(Mpad + 1):
                    G[i, j] = (Ival(i + j) + Ival(abs(i - j))) / 2
            P = mp.inverse(M) * G * Wp
            E = mp.matrix(Mpad + 1, N + 1)
            for k in range(Mpad + 1):
                for j in range(N + 1):
                    E[k, j] = mp.chebyt(j, xp[k])
            nodes = xp
        cache[key] = (P, E, nodes, Lt, lm)
    P, E, nodes, Lt, lm = cache[key]
    tn = [t0 + h * (1 + s) / 2 for s in nodes]
    c = mp.matrix(N + 1, 1)
    c[0] = y0
    for _ in range(60):
        yv = E * c
        F = mp.matrix([f(tn[k], yv[k]) for k in range(len(tn))])
        R = Lt * c - lm * y0 - (h / 2) * (P * F)
        J = Lt - (h / 2) * (P * mp.diag([fy(tn[k], yv[k]) for k in range(len(tn))]) * E)
        dc = mp.lu_solve(J, R)
        c -= dc
        if mp.norm(dc) < mp.mpf(10) ** (-45):
            break
    return sum(c[j] for j in range(N + 1))       # y(t0 + h) = trace at tau = +1


def order_study(N, mode, prob, Mpad=None, T=1, ns=(4, 8, 16, 32)):
    f, fy, exact, y0 = prob
    errs = []
    for n in ns:
        h = mp.mpf(T) / n
        y = mp.mpf(y0)
        for s in range(n):
            y = solve_slab(N, mode, f, fy, s * h, h, y, Mpad)
        errs.append(abs(y - exact(mp.mpf(T))))
    rates = [float(mp.log(errs[i] / errs[i + 1], 2)) for i in range(len(errs) - 1)]
    return errs, rates


probs = {
    "y'=-y^2": (lambda t_, y: -y * y, lambda t_, y: -2 * y, lambda T: 1 / (1 + T), 1),
    "y'=cos(t) y": (lambda t_, y: mp.cos(t_) * y, lambda t_, y: mp.cos(t_), lambda T: mp.exp(mp.sin(T)), 1),
}
print("\n== Rem 4.6: slab-end order, nonlinear and time-dependent problems (T = 1, n = 4,8,16,32 slabs)")
summary = {}
for pname, prob in probs.items():
    for N in range(1, 5):
        for mode, Mpad in (("galerkin", None), ("cgl", None), ("padded", 2 * N)):
            errs, rates = order_study(N, mode, prob, Mpad)
            summary[(pname, N, mode)] = rates[-1]
            print(f"   {pname:12s} N={N} {mode:9s}{'' if Mpad is None else f'(M={Mpad})':7s} "
                  f"err={mp.nstr(errs[-1], 3):>10s} rates={[round(r, 2) for r in rates]}")
for pname in probs:
    for N in range(1, 5):
        check(f"{pname}, N={N}: exact (Galerkin) integration gives slab-end order >= 2N+1={2*N+1} "
              f"(observed {summary[(pname, N, 'galerkin')]:.2f})",
              summary[(pname, N, 'galerkin')] > 2 * N + 1 - 0.35)
        cg = summary[(pname, N, "cgl")]
        expect = N + 1 if N % 2 else N + 2
        check(f"{pname}, N={N}: CGL collocation slab-end order = {expect} (N+1 for odd N, N+2 for even N), "
              f"observed {cg:.2f}", abs(cg - expect) < 0.35)
        check(f"{pname}, N={N}: padded collocation M=2N slab-end order >= 2N+1 - 0.35, "
              f"observed {summary[(pname, N, 'padded')]:.2f}", summary[(pname, N, 'padded')] > 2 * N + 1 - 0.35)

print("\n== Rem 4.7: Prothero-Robinson y' = lam (y - sin t) + cos t, lam = -1e8 (and -1e3)")
g, gp = mp.sin, mp.cos
pr_err = {}
for lam_exp in (8, 3):
    lam = -mp.mpf(10) ** lam_exp
    prob = (lambda t_, y, lam=lam: lam * (y - g(t_)) + gp(t_), lambda t_, y, lam=lam: lam, lambda T: g(T), 0)
    for N in range(1, 5):
        if lam_exp == 8:
            errs, rates = order_study(N, "galerkin", prob, ns=(8, 16, 32, 64))
            summary[("pr", N)] = rates[-1]
            pr_err[(lam_exp, N, "galerkin")] = errs[1]
            print(f"   lam=-1e{lam_exp} N={N} exact Pi_N forcing: err(16 slabs)={mp.nstr(errs[1], 3)} "
                  f"rates={[round(r, 2) for r in rates]}")
        else:
            errs, _ = order_study(N, "galerkin", prob, ns=(16,))
            pr_err[(lam_exp, N, "galerkin")] = errs[0]
        errs, _ = order_study(N, "cgl", prob, ns=(16,))
        pr_err[(lam_exp, N, "cgl")] = errs[0]
        print(f"   lam=-1e{lam_exp} N={N}, 16 slabs, slab-end error: Pi_N forcing "
              f"{mp.nstr(pr_err[(lam_exp, N, 'galerkin')], 2)} / I_N (CGL) forcing {mp.nstr(pr_err[(lam_exp, N, 'cgl')], 2)}")
for N in range(1, 5):
    check(f"Prothero-Robinson stiff limit, exact Pi_N forcing, N={N}: slab-end order reduced to N+1={N+1} "
          f"(observed {summary[('pr', N)]:.2f})", abs(summary[("pr", N)] - (N + 1)) < 0.35)
for N in range(2, 5):
    a, b = pr_err[(8, N, "galerkin")], pr_err[(8, N, "cgl")]
    check(f"Prothero-Robinson lam=-1e8, N={N}: CGL-collocated forcing is more accurate at the slab end "
          f"({mp.nstr(b, 2)} vs {mp.nstr(a, 2)}, ratio < 1e-3)", b < a * mp.mpf("1e-3"))
finish()
