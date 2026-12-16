"""T1 checks, Sections 2-3: lifting operators, Legendre-test equivalence, weighted product.

Verifies (exact rational arithmetic with SymPy unless stated):
  Prop 2.2  lifting property, closed forms l^+ = (P_N' + P_{N+1}')/2,
            l^- = (-1)^N (P_{N+1}' - P_N')/2, l^-(x) = l^+(-x),
            l^+(1) = (N+1)^2/2, l^+(-1) = (-1)^N (N+1)/2,  N = 1..12
  Prop 2.3  Chebyshev-trial / Legendre-test equivalence (nonsingular moment maps, M SPD)
  Rem  2.4  spectrum / condition number of the Chebyshev mass matrix (float)
  Prop 2.5  weighted lifting mass c_N = int l_w^+ = 2 / (pi (2 floor(N/2) + 1)) -> 0
            and the weighted-Galerkin conservation defect (float, Burgers, periodic)
"""
import numpy as np
import sympy as sp
from t1_common import check, finish, mass, dmat, lift, vander, cgl, int_T

x = sp.symbols("x")
NMAX = 12


def cheb_coeffs(expr, N):
    """Exact Chebyshev coefficients of a polynomial expression of degree <= N."""
    p = sp.Poly(sp.expand(expr), x)
    c = [sp.Integer(0)] * (N + 1)
    rem = p
    for j in range(N, -1, -1):
        Tj = sp.Poly(sp.chebyshevt(j, x), x)
        lc = rem.coeff_monomial(x**j)
        lt = Tj.coeff_monomial(x**j)
        c[j] = sp.Rational(lc) / lt if lc != 0 else sp.Integer(0)
        rem = rem - Tj * c[j]
    assert rem.is_zero
    return c


def from_cheb(c):
    return sum(cj * sp.chebyshevt(j, x) for j, cj in enumerate(c))


def exact_mass(N):
    return sp.Matrix(N + 1, N + 1,
                     lambda i, j: sp.integrate(sp.chebyshevt(i, x) * sp.chebyshevt(j, x), (x, -1, 1)))


print("== Prop 2.2: lifting operators")
ok_all = True
for N in range(1, NMAX + 1):
    lp = sum(sp.Rational(2 * j + 1, 2) * sp.legendre(j, x) for j in range(N + 1))
    lm = sum(sp.Rational(2 * j + 1, 2) * (-1) ** j * sp.legendre(j, x) for j in range(N + 1))
    closed_p = (sp.diff(sp.legendre(N, x), x) + sp.diff(sp.legendre(N + 1, x), x)) / 2
    closed_m = (-1) ** N * (sp.diff(sp.legendre(N + 1, x), x) - sp.diff(sp.legendre(N, x), x)) / 2
    ok = sp.expand(lp - closed_p) == 0 and sp.expand(lm - closed_m) == 0
    ok &= sp.expand(lm - lp.subs(x, -x)) == 0
    # lifting property against the Chebyshev basis
    for j in range(N + 1):
        Tj = sp.chebyshevt(j, x)
        ok &= sp.integrate(lp * Tj, (x, -1, 1)) == Tj.subs(x, 1)
        ok &= sp.integrate(lm * Tj, (x, -1, 1)) == Tj.subs(x, -1)
    ok &= lp.subs(x, 1) == sp.Rational((N + 1) ** 2, 2)
    ok &= lp.subs(x, -1) == (-1) ** N * sp.Rational(N + 1, 2)
    # agreement with the coefficient-space formula M c = [T_j(1)] used in t1_common
    cp = cheb_coeffs(lp, N)
    ok &= np.allclose(np.array(cp, dtype=float), lift(N, +1), rtol=0, atol=1e-10 * (N + 1) ** 2)
    if N <= 4:
        print(f"   N={N}: Chebyshev coefficients of l^+ = {cp}")
    ok_all &= ok
check("lifting property + closed forms + endpoint values, N=1..12", ok_all)

print("== Prop 2.3: Chebyshev-trial / Legendre-test equivalence")
ok_all = True
for N in range(1, NMAX + 1):
    # map Chebyshev coefficients -> Legendre moments int P_i R
    G = sp.Matrix(N + 1, N + 1,
                  lambda i, j: sp.integrate(sp.legendre(i, x) * sp.chebyshevt(j, x), (x, -1, 1)))
    ok = G.det() != 0
    # upper triangular with nonzero diagonal (degree argument): int P_i T_j = 0 for j < i
    ok &= all(G[i, j] == 0 for i in range(N + 1) for j in range(i))
    M = exact_mass(N)
    ok &= all(M[:k, :k].det() > 0 for k in range(1, N + 2))  # Sylvester: SPD
    ok_all &= ok
check("Legendre-moment map nonsingular (triangular), Chebyshev mass SPD, N=1..12", ok_all)

print("== Rem 2.4: Chebyshev mass-matrix spectrum (relation of ||c||_2 to ||p||_L2)")
for N in (2, 4, 6, 8, 12, 16):
    ev = np.linalg.eigvalsh(mass(N))
    print(f"   N={N:2d}: lambda_min={ev[0]:.4f}  lambda_max={ev[-1]:.4f}  cond={ev[-1]/ev[0]:.3f}")
conds = [np.linalg.cond(mass(N)) for N in range(1, 17)]
check("Chebyshev mass matrix: cond(M_N) <= 1.5 N + 2 for N <= 16 (linear growth, observed)",
      all(c <= 1.5 * N + 2 for N, c in zip(range(1, 17), conds)))

print("== Prop 2.5: Chebyshev-weighted inner product destroys conservation")
ok_all = True
for N in range(1, NMAX + 1):
    # weighted Riesz representer of evaluation at +1 in P_N: sum_j T_j(1) T_j / (pi c_j / 2)
    lw = sum((sp.Rational(1, 1) if j == 0 else 2) / sp.pi * sp.chebyshevt(j, x) for j in range(N + 1))
    w = 1 / sp.sqrt(1 - x**2)
    # weighted lifting property (spot check against T_N)
    if N <= 6:
        val = sp.integrate(lw * sp.chebyshevt(N, x) * w, (x, -1, 1))
        ok_all &= sp.simplify(val - 1) == 0
    cN = sp.integrate(lw, (x, -1, 1))
    ok_all &= sp.simplify(cN - 2 / (sp.pi * (2 * (N // 2) + 1))) == 0
    if N <= 6 or N == NMAX:
        print(f"   N={N:2d}: c_N = int l_w^+ = {sp.nsimplify(cN)} = {float(cN):.5f}")
check("c_N = 2/(pi(2 floor(N/2)+1)) != 1, c_N -> 0", ok_all)

# Semi-discrete periodic Burgers on K elements: d/dt sum_i int u_i for (a) unweighted,
# (b) weighted Galerkin, with Rusanov fluctuations; random (discontinuous) data.
rng = np.random.default_rng(1)
N, K = 4, 7
V = vander(N)
W = np.linalg.inv(V)
D = dmat(N)
f = lambda u: 0.5 * u * u
U = rng.standard_normal((K, N + 1))
lp_u, lm_u = lift(N, +1), lift(N, -1)
j = np.arange(N + 1)
lw_p = np.where(j == 0, 1.0, 2.0) / np.pi
lw_m = lw_p * (-1.0) ** j
uR_tr = U @ np.ones(N + 1)            # u_i(+1)
uL_tr = U @ (-1.0) ** j               # u_i(-1)


def rus(ul, ur):
    s = max(abs(ul), abs(ur))
    a = 0.5 * (f(ur) - f(ul))
    return a - 0.5 * s * (ur - ul), a + 0.5 * s * (ur - ul)   # D^-, D^+


dsum = {"unweighted": 0.0, "weighted": 0.0}
defect_pred = 0.0
cN = 2 / (np.pi * (2 * (N // 2) + 1))
for i in range(K):
    Dm_right, _ = rus(uR_tr[i], uL_tr[(i + 1) % K])
    _, Dp_left = rus(uR_tr[(i - 1) % K], uL_tr[i])
    dF = D @ (W @ f(V @ U[i]))
    for name, (lp_, lm_) in {"unweighted": (lp_u, lm_u), "weighted": (lw_p, lw_m)}.items():
        rhs = -(dF + lp_ * Dm_right + lm_ * Dp_left)
        dsum[name] += int_T(N) @ rhs
    defect_pred += (cN - 1.0) * (f(uR_tr[i]) - f(uL_tr[i]))
print(f"   d/dt sum int u: unweighted {dsum['unweighted']:.3e}, weighted {dsum['weighted']:.6f}, "
      f"predicted (c_N-1) sum_i [f(u_i(1)) - f(u_i(-1))] = {defect_pred:.6f}")
check("unweighted strong form conserves sum int u (semi-discrete)", abs(dsum["unweighted"]) < 1e-12)
check("weighted form has the predicted O(1) conservation defect",
      abs(dsum["weighted"] - defect_pred) < 1e-12 and abs(defect_pred) > 1e-2)
finish()
