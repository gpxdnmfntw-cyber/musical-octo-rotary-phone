"""Shared helpers for the T1 check scripts (docs/theory/T1-spacetime-dg.md).

Conventions (identical to the chapter's implementation contract):
  * reference interval [-1, 1]; CGL nodes x_k = cos(pi k / N), k = 0..N
    (x_0 = +1, x_N = -1, i.e. DESCENDING order);
  * a polynomial p in P_N is stored by its Chebyshev coefficients c_j, p = sum_j c_j T_j;
  * space-time element arrays are X[tau_index, xi_index] (xi fastest in C order),
    systems X[comp, tau_index, xi_index];
  * all integrals are unweighted L^2(-1, 1).
"""
import sys
import numpy as np
from numpy.polynomial import chebyshev as C
from numpy.polynomial import legendre as L

_results = []


def check(name, ok, detail=""):
    ok = bool(ok)
    _results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


def finish():
    n_fail = sum(1 for r in _results if not r)
    print(f"\n{len(_results) - n_fail}/{len(_results)} checks passed")
    sys.exit(1 if n_fail else 0)


# ---------------------------------------------------------------- 1D Chebyshev tools (float64)
def cgl(N):
    return np.cos(np.pi * np.arange(N + 1) / N)


def vander(N, x=None):
    """V[k, j] = T_j(x_k)  (coefficients -> nodal values)."""
    x = cgl(N) if x is None else np.asarray(x, dtype=float)
    return C.chebvander(x, N)


def int_T(n):
    """[int_{-1}^1 T_j dx]_{j=0..n}."""
    j = np.arange(n + 1)
    r = np.zeros(n + 1)
    ev = j % 2 == 0
    r[ev] = 2.0 / (1.0 - j[ev] ** 2)
    return r


def mass(N):
    """Unweighted Chebyshev mass matrix M_ij = int T_i T_j."""
    I = int_T(2 * N)
    M = np.empty((N + 1, N + 1))
    for i in range(N + 1):
        for j in range(N + 1):
            M[i, j] = 0.5 * (I[i + j] + I[abs(i - j)])
    return M


def dmat(N):
    """Coefficient-space derivative: coeffs(p') = D @ coeffs(p)."""
    D = np.zeros((N + 1, N + 1))
    for j in range(N + 1):
        e = np.zeros(N + 1)
        e[j] = 1.0
        d = C.chebder(e)
        D[: len(d), j] = d
    return D


def ones_tr(N):
    """Row vector giving p(+1) from coefficients."""
    return np.ones(N + 1)


def alt_tr(N):
    """Row vector giving p(-1) from coefficients."""
    return (-1.0) ** np.arange(N + 1)


def lift(N, side):
    """Chebyshev coefficients of l^{+} (side=+1) or l^{-} (side=-1):
    int l^{pm} p = p(pm 1) for all p in P_N  <=>  M c = [T_j(pm 1)]_j."""
    rhs = ones_tr(N) if side > 0 else alt_tr(N)
    return np.linalg.solve(mass(N), rhs)


def leg_proj_matrix(Nfrom, Nto):
    """Unweighted L^2 projection P_Nfrom -> P_Nto in Chebyshev coefficients."""
    Mto = mass(Nto)
    I = int_T(Nfrom + Nto)
    G = np.empty((Nto + 1, Nfrom + 1))
    for i in range(Nto + 1):
        for j in range(Nfrom + 1):
            G[i, j] = 0.5 * (I[i + j] + I[abs(i - j)])
    return np.linalg.solve(Mto, G)


def gauss(n):
    return L.leggauss(n)
