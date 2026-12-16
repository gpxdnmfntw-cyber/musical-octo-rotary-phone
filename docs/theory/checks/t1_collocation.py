"""T1 checks, Section 6: CGL collocation, aliasing, SBP, padding.

Verifies:
  Prop 6.1  aliasing identity T_{2pN +- j}(x_k) = T_j(x_k) on CGL nodes (exact, N = 1..12)
  Ex   6.2  I_N(T_N^2/2) = 1/2 vs Legendre projection Pi_N vs Chebyshev truncation;
            Chebyshev truncation does not preserve the integral, Pi_N does
  Prop 6.3  diagonal-norm SBP on N+1 CGL nodes with the collocation derivative exists iff N <= 2
            (least-squares residual), while it exists on LGL nodes for all N; Clenshaw-Curtis degree
  Prop 6.4 (cited, Jiang-Shu)  exact-integration (padded) DG for Burgers with Rusanov fluctuations:
            d/dt ||u||^2/2 <= 0 for every periodic state; CGL collocation violates it (aliasing)
"""
import numpy as np
import sympy as sp
from numpy.polynomial import legendre as Leg
from t1_common import check, finish, cgl, vander, dmat, lift, leg_proj_matrix, int_T, mass

print("== Prop 6.1: aliasing on CGL nodes")
ok = True
for N in range(1, 13):
    k = sp.symbols("k", integer=True)
    for j in range(N + 1):
        for p in range(0, 3):
            for sgn in (+1, -1):
                n = 2 * p * N + sgn * j
                if n < 0:
                    continue
                for kk in range(N + 1):
                    xk = sp.cos(sp.pi * kk / N)
                    ok &= sp.simplify(sp.chebyshevt(n, xk) - sp.chebyshevt(j, xk)) == 0 if N <= 4 else \
                        abs(np.cos(n * np.pi * kk / N) - np.cos(j * np.pi * kk / N)) < 1e-12
check("T_{2pN +- j}(x_k) == T_j(x_k) on CGL nodes, N=1..12 (exact for N<=4)", ok)

print("== Ex 6.2: interpolation vs Legendre projection vs Chebyshev truncation of u^2/2, u = T_N")
for N in (2, 3, 4, 6):
    V = vander(N)
    W = np.linalg.inv(V)
    u = np.zeros(N + 1)
    u[N] = 1.0
    interp = W @ (0.5 * (V @ u) ** 2)
    full = np.zeros(2 * N + 1)
    full[0], full[2 * N] = 0.25, 0.25                          # T_N^2/2 = (T_0 + T_2N)/4
    proj = leg_proj_matrix(2 * N, N) @ full
    trunc = full[: N + 1]
    I_exact = int_T(2 * N) @ full
    print(f"   N={N}: I_N -> {np.round(interp, 4)}, Pi_N -> {np.round(proj, 4)}, trunc -> {np.round(trunc, 4)}")
    print(f"         integrals: exact {I_exact:.6f}, Pi_N {int_T(N) @ proj:.6f}, trunc {int_T(N) @ trunc:.6f}, "
          f"I_N {int_T(N) @ interp:.6f}")
    check(f"N={N}: I_N(T_N^2/2) == 1/2 (aliasing of T_2N onto T_0)", np.allclose(interp, np.eye(N + 1)[0] * 0.5))
    check(f"N={N}: Legendre projection preserves the integral, Chebyshev truncation does not",
          abs(int_T(N) @ proj - I_exact) < 1e-13 and abs(int_T(N) @ trunc - I_exact) > 1e-3)

print("== Prop 6.3: diagonal-norm SBP property  H D + D^T H = diag(-1, 0, ..., 0, 1)")


def sbp_residual(x):
    """least-squares residual of the linear problem for diagonal H given nodes x (ascending)."""
    n = len(x)
    N = n - 1
    Vx = np.polynomial.chebyshev.chebvander(x, N)
    Dn = Vx @ dmat(N) @ np.linalg.inv(Vx)
    B = np.zeros((n, n))
    B[0, 0], B[-1, -1] = -1.0, 1.0
    # unknown h (n); equations (H D + D^T H)_{ab} = h_a D_ab + h_b D_ba
    rows, rhs = [], []
    for a in range(n):
        for b in range(n):
            r = np.zeros(n)
            r[a] += Dn[a, b]
            r[b] += Dn[b, a]
            rows.append(r)
            rhs.append(B[a, b])
    Amat, rhs = np.array(rows), np.array(rhs)
    h, *_ = np.linalg.lstsq(Amat, rhs, rcond=None)
    return np.linalg.norm(Amat @ h - rhs), h


for N in range(1, 11):
    xc = np.sort(cgl(N))
    rc, hc = sbp_residual(xc)
    xl = np.sort(np.concatenate([[-1, 1], np.real(Leg.legroots(Leg.legder(np.eye(N + 1)[N])))])) if N > 1 else np.array([-1.0, 1.0])
    rl, hl = sbp_residual(xl)
    expect_cgl = N <= 2
    check(f"N={N:2d}: SBP diag norm on CGL {'exists' if rc < 1e-10 else 'does NOT exist'} (residual {rc:.1e}); "
          f"on LGL exists (residual {rl:.1e})", (rc < 1e-10) == expect_cgl and rl < 1e-10)

# Clenshaw-Curtis exactness degree on N+1 CGL nodes
for N in range(1, 11):
    x = cgl(N)
    V = vander(N)
    wcc = np.linalg.solve(V.T, int_T(N))       # weights integrating P_N exactly
    deg = N
    while True:
        p = np.zeros(deg + 2)
        p[deg + 1] = 1.0
        if abs(wcc @ np.polynomial.chebyshev.chebval(x, p) - int_T(deg + 1)[deg + 1]) > 1e-12:
            break
        deg += 1
    expect = N if N % 2 else N + 1
    check(f"N={N:2d}: Clenshaw-Curtis (CGL) degree of exactness {deg} == {expect} (< 2N-1 = {2*N-1} for N>=3)",
          deg == expect and (deg >= 2 * N - 1) == (N <= 2))

print("== Prop 6.4: square-entropy stability, padded (exact) vs CGL-collocated Burgers flux")
rng = np.random.default_rng(3)


def dEdt(U, mode, N):
    K = U.shape[0]
    V = vander(N)
    W = np.linalg.inv(V)
    D = dmat(N)
    lp, lm = lift(N, 1), lift(N, -1)
    Mm = mass(N)
    j = np.arange(N + 1)
    uR, uL = U @ np.ones(N + 1), U @ (-1.0) ** j
    f = lambda u: 0.5 * u * u
    tot = 0.0
    for i in range(K):
        if mode == "cgl":
            F = W @ f(V @ U[i])
            dF = D @ F
        else:                                     # exact: f(u) in P_2N, projected derivative
            M2 = 2 * N
            V2 = vander(M2, cgl(M2))[:, : N + 1]
            F2 = np.linalg.inv(vander(M2)) @ f(V2 @ U[i])
            dF = leg_proj_matrix(M2, N) @ (dmat(M2) @ F2)
        def rus(a, b):
            s = max(abs(a), abs(b))
            h = 0.5 * (f(b) - f(a))
            return h - 0.5 * s * (b - a), h + 0.5 * s * (b - a)
        Dm, _ = rus(uR[i], uL[(i + 1) % K])
        _, Dp = rus(uR[(i - 1) % K], uL[i])
        rhs = -(dF + lp * Dm + lm * Dp)
        tot += U[i] @ Mm @ rhs
    return tot


for N in (2, 3, 4):
    vals = {"exact": [], "cgl": []}
    for trial in range(400):
        U = rng.standard_normal((5, N + 1)) * np.array([1.0] + [2.0] * N)
        for mode in vals:
            vals[mode].append(dEdt(U, mode, N))
    mx_e, mx_c = max(vals["exact"]), max(vals["cgl"])
    frac = np.mean(np.array(vals["cgl"]) > 1e-12)
    check(f"N={N}: exact integration d/dt ||u||^2/2 <= 0 on 400 random states (max {mx_e:.2e})", mx_e < 1e-12)
    check(f"N={N}: CGL collocation produces energy in {100*frac:.0f}% of states (max {mx_c:.2e})", mx_c > 1e-6)
finish()
