"""T5 check: treatment of the axis r=0 -- (P) plain map [0,R]->[-1,1] vs (E) even-parity basis.

Compared on the Dirichlet eigenproblem  -(1/r)(r u')' = lam u, u(R)=0, lam_n=(j_{0,n}/R)^2
(R=1) and on conditioning / stiffness scaling / lifting-operator growth.

  P-Gal : Galerkin, r-weighted, polynomials of degree N in r, natural regularity at r=0
  P-col : pseudospectral collocation, CGL nodes in r, strong form u''+u'/r, pole condition u_r(0)=0 (generalized
          eigenproblem; the variant with the row at r=0 replaced by 2u'' is reported separately: it has a spurious mode)
  E-Gal : Galerkin in s=r^2 (basis T_k(2s-1)=T_{2k}(r)), even polynomials of degree 2M in r
  E-col : collocation in s on CGL nodes, strong form 4(s u_s)_s, row at s=0: 4u_s
"""
import numpy as np, scipy.linalg as sl, scipy.special as sp
import sympy as sy
from t5_common import *

j0 = sp.jn_zeros(0, 8) ** 2


def cheb_diff(N):
    x = cgl(N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1.0) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(1))
    return x, D


def constrained(M, K, nodeval):
    # impose u(R)=0 : coefficient vector in null space of the evaluation functional
    Z = sl.null_space(nodeval[None, :])
    return Z.T @ M @ Z, Z.T @ K @ Z, Z


def gal_eigs(kind, N):
    if kind == "P":
        M, K = elem_mats(N, 0.0, 1.0, lambda x: x, lambda x: x)
    else:
        M, K = elem_mats(N, 0.0, 1.0, lambda x: 0.5 + 0 * x, lambda x: 2 * x)
    v, _ = trace(N, +1)
    Mc, Kc, Z = constrained(M, K, v)
    w = sl.eigh(Kc, Mc, eigvals_only=True)
    return w, np.linalg.cond(M), np.linalg.cond(Mc)


def col_eigs(kind, N, variant="pole"):
    x, D = cheb_diff(N)
    t = 0.5 * (1 + x)  # t in [0,1], t[0]=1 (boundary), t[N]=0
    D1, D2 = 2 * D, 4 * D @ D
    if kind == "P":
        L = D2.copy()
        L[:-1] += np.diag(1 / t[:-1]) @ D1[:-1]
        if variant == "pole":  # u(1)=0 and u_r(0)=0 imposed as constraint rows (generalized eigenproblem)
            A = -L.copy(); B = np.eye(N + 1)
            A[0] = 0; A[0, 0] = 1; B[0] = 0
            A[-1] = D1[-1]; B[-1] = 0
            w = sl.eigvals(A, B)
            w = w[np.isfinite(w)]
            return np.sort_complex(w[np.abs(w) < 1e12])
        L[-1] = 2 * D2[-1]  # row replacement 2u_rr (variant "row")
    else:  # s-variable, 4 (s u_s)_s = 4 (s u_ss + u_s); at s=0 the equation itself is the pole condition
        L = 4 * (np.diag(t) @ D2 + D1)
    A = -L[1:, 1:]
    return np.sort_complex(np.linalg.eigvals(A))


def main():
    # identity T_k(2x^2-1)=T_{2k}(x)
    xs = sy.symbols("x")
    ok = all(sy.expand(sy.chebyshevt(k, 2 * xs ** 2 - 1) - sy.chebyshevt(2 * k, xs)) == 0 for k in range(0, 9))
    check("T_k(2x^2-1)=T_{2k}(x), k<=8 (even-parity basis == Chebyshev in s=r^2)", ok)

    print("\nrel. error of first 5 Dirichlet eigenvalues, vs degrees of freedom")
    print("  dofs |   P-Gal    P-col(pole)   E-Gal      E-col")
    res = {}
    for n in [6, 8, 10, 12, 14, 16]:
        # equal dof count n: P uses degree n+1 minus constraint -> n dofs; E uses degree n in s -> n dofs
        row = []
        wP, _, _ = gal_eigs("P", n)
        wE, _, _ = gal_eigs("E", n)
        cP = col_eigs("P", n)
        cE = col_eigs("E", n)
        for w in (wP, cP, wE, cE):
            e = np.max(np.abs(np.sort(w.real)[:5] - j0[:5]) / j0[:5])
            row.append(e)
        res[n] = row
        print("  %4d | " % n + "  ".join("%9.2e" % e for e in row))
    # equal dofs: n dofs after the Dirichlet constraint in both Galerkin variants
    check("E-Gal >= 1e3x more accurate than P-Gal at 12 dofs", res[12][2] < 1e-3 * res[12][0],
          "P %.1e E %.1e" % (res[12][0], res[12][2]))
    check("E-Gal eigenvalue error < 1e-8 with 12 dofs", res[12][2] < 1e-8, "%.1e" % res[12][2])
    check("E-Gal at 16 dofs reaches roundoff plateau (<1e-12)", res[16][2] < 1e-12)
    dofs_tol = {}
    for kind in "PE":
        for n in range(4, 40):
            w, _, _ = gal_eigs(kind, n)
            if len(w) >= 5 and np.max(np.abs(w[:5] - j0[:5]) / j0[:5]) < 1e-8:
                dofs_tol[kind] = (n, w.max())
                break
    print("\ndofs needed for 1e-8 on first 5 eigenvalues, and spectral radius there:", dofs_tol)
    check("E needs fewer dofs than P for 1e-8", dofs_tol["E"][0] < dofs_tol["P"][0])
    check("at equal accuracy E spectral radius <= P spectral radius", dofs_tol["E"][1] <= dofs_tol["P"][1])

    print("\nspectral radius of M^-1 K (explicit-stiffness proxy), cond(M) [Chebyshev basis], growth vs N")
    print("   N |  P rho     E rho    | P cond(M)   E cond(M)")
    Ns = [4, 8, 16, 24, 32]
    rP, rE, cP, cE = [], [], [], []
    for N in Ns:
        wP, c1, _ = gal_eigs("P", N)
        wE, c2, _ = gal_eigs("E", N)
        rP.append(wP.max()); rE.append(wE.max()); cP.append(c1); cE.append(c2)
        print("  %3d | %9.3e %9.3e | %9.3e %9.3e" % (N, wP.max(), wE.max(), c1, c2))
    sl_P = np.polyfit(np.log(Ns[1:]), np.log(rP[1:]), 1)[0]
    sl_E = np.polyfit(np.log(Ns[1:]), np.log(rE[1:]), 1)[0]
    print("  fitted exponents rho~N^p : P %.2f  E %.2f" % (sl_P, sl_E))
    check("stiffness scaling rho ~ N^p with 3.3<p<4.3 for both", 3.3 < sl_P < 4.3 and 3.3 < sl_E < 4.3)
    check("cond(M) grows slower for E (cond ratio P/E at N=32 > 100)", cP[-1] / cE[-1] > 100, "%.0f" % (cP[-1] / cE[-1]))
    # implicit slab operator A = A_t (x) M + (dt/2) M_t (x) K with Robin Bi=1 at r=1, Nt=3: conditioning at equal accuracy
    from t5_model import time_mats
    Mt, At, v0, xg, wg, V = time_mats(3)
    cs = {}
    for kind, N in (("P", dofs_tol["P"][0] + 1), ("E", dofs_tol["E"][0] + 1)):  # +1: no Dirichlet constraint here
        M, K = elem_mats(N, 0., 1., (lambda x: x) if kind == "P" else (lambda x: 0.5 + 0 * x),
                         (lambda x: x) if kind == "P" else (lambda x: 2 * x))
        v, _ = trace(N, 1)
        K = K + np.outer(v, v)
        for dt in (0.01, 1.0, 100.0):
            A = np.kron(At, M) + 0.5 * dt * np.kron(Mt, K)
            d = 1 / np.sqrt(np.abs(np.diag(A)))
            cs[(kind, dt)] = (np.linalg.cond(A), np.linalg.cond(A * d[:, None] * d[None, :]))
    print("\nslab operator cond (raw, Jacobi-scaled) at equal accuracy:", {k_: tuple("%.1e" % x for x in v_) for k_, v_ in cs.items()})
    check("slab operator: E conditioning <= P at equal accuracy (raw, all dt)", all(cs[("E", d_)][0] <= cs[("P", d_)][0] for d_ in (0.01, 1.0, 100.0)))

    # collocation conditioning/pollution: spurious eigenvalues (non-real or negative) ?
    bad = {}
    for kind in "PE":
        w = col_eigs(kind, 24)
        bad[kind] = (np.abs(w.imag).max(), w.real.min())
    print("\ncollocation N=24: max|Im lam|, min Re lam  P(pole):", bad["P"], " E:", bad["E"])
    check("E-col and P-col(pole condition) eigenvalues real positive at N=24", all(b[0] < 1e-6 and b[1] > 0 for b in bad.values()))
    wrow = col_eigs("P", 24, "row")
    print("variant P-col with row 2u_rr replacing the r=0 equation, N=24: min Re lam = %.3g (one spurious negative mode)" % wrow.real.min())
    check("OBSERVATION: the 2u_rr row-replacement variant has a spurious negative eigenvalue (not representative of polar collocation)", wrow.real.min() < 0)
    # fair comparison of the three accurate methods at equal accuracy: dofs for 1e-8
    nP_col = None
    for n in range(6, 40):
        w = col_eigs("P", n)
        w = np.sort(w.real)[:5]
        if np.max(np.abs(w - j0[:5]) / j0[:5]) < 1e-8:
            nP_col = n
            break
    print("dofs for 1e-8: P-Gal %s, P-col(pole) %s, E-Gal %s" % (dofs_tol["P"][0], nP_col, dofs_tol["E"][0]))
    check("E-Gal dofs for 1e-8 <= P-Gal dofs (12 vs 15, i.e. 20%% fewer; E uses degree 2n in r)", dofs_tol["E"][0] < dofs_tol["P"][0])
    finish()


if __name__ == "__main__":
    main()
