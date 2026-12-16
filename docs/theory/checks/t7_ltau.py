"""T7 checks, Section 4: Kronecker structure of the frozen-coefficient element operator and the spectral
structure of L_tau = d/dtau + l^- ev_{-1}.

  Prop 4.1  constant coefficients + upwind (or Rusanov) fluctuations: the element block is exactly
            sum_f (r_f l_f^T) (x) (L_tau (x) I + nu I (x) G_f); for upwind G_f = |lambda_f| L (lambda_f > 0)
            or |lambda_f| P L P (lambda_f < 0, P = parity) with the SAME matrix L = L_tau.
  Prop 4.2  spec(L_tau) = { z/2 : z pole of the Pade approximant R_{N,N+1} }, Re > 0, simple (proof via Kummer's
            equation, checked in exact arithmetic for N <= 40; eigenvalue separation measured for N <= 16).
  Rem  4.3  non-normality: condition number of the eigenvector matrix (optimally column-scaled, in the L2
            (Legendre-orthonormal) coordinates, i.e. basis independent) grows geometrically with N; Henrici
            departure; unitary (complex Schur) form has condition 1.
  Prop 4.4  fast inverse by diagonalization: X = S [ (S^-1 F Z^-T) / (theta_k + mu_j) ] Z^T; denominators
            bounded away from 0; accuracy vs N compared with a dense solve; Schur (Bartels-Stewart) variant.
  Prop 4.5  stage (tau) diagonalization: coefficients constant in tau  =>  L_tau (x) I + I (x) G decouples into
            N+1 shifted systems theta_k I + G; exact (TDL == LINE, TDJ == BJ) when phi = 0.
"""
import numpy as np
import mpmath as mp
from t1_common import check, finish
from t7_common import (Ops, make_slab, kfd_element_blocks, kfd_apply, td_element_blocks, TDLine, prec_line,
                       Slab, Euler, project_state)

rng = np.random.default_rng(5)

print("== Prop 4.1: Kronecker-sum structure for constant coefficients")
for N in (1, 3, 6):
    op = Ops(N, 2 * N + 1)
    Pm = np.diag(op.alt)
    L = op.Lt
    Gp = op.D + np.outer(op.lm, op.alt)                    # lambda > 0: D + l^- e_-^T
    Gm = -op.D + np.outer(op.lp, op.one)                   # lambda < 0: |lambda| (-D + l^+ e_+^T)
    d = max(np.abs(Gp - L).max(), np.abs(Gm - Pm @ L @ Pm).max())
    check(f"N={N}: upwind xi-operators are L and P L P ({d:.1e})", d < 1e-12)
for flux in ("roe", "rusanov"):
    for N in (2, 5):
        # uniform state, no area source: exact blocks == KFD blocks
        ph = Euler()
        const = lambda x, t: np.array([1 + 0 * x, 0.3 + 0 * x, 1 / (1.4 * 0.4) + 0.045 + 0 * x])
        U = project_state(const, ph, N, 4, 0.7)
        sl = Slab(ph, N, 4, 0.7, U, M=2 * N + 1, flux=flux)
        sl.jacobian()
        Bk, parts = kfd_element_blocks(sl, True)
        d = np.abs(Bk[1:-1] - sl.Bd[1:-1]).max() / np.abs(sl.Bd).max()
        check(f"Euler uniform state, {flux}, N={N}: KFD block == exact block ({d:.1e})", d < 1e-12)
        v = rng.standard_normal(sl.K * sl.b)
        x1 = kfd_apply(sl, parts, v).reshape(sl.K, sl.b)
        x0 = np.linalg.solve(Bk, v.reshape(sl.K, sl.b, 1))[..., 0]
        d = np.abs(x1 - x0).max() / np.abs(x0).max()
        check(f"   fast-diagonalization apply == dense solve ({d:.1e})", d < 1e-9)

print("== Prop 4.2: spec(L_tau) = poles(R_{N,N+1}) / 2")
mp.mp.dps = 60


def pade_den(N):
    f = mp.factorial
    return [f(N + 1) * f(2 * N + 1 - i) / (f(2 * N + 1) * f(i) * f(N + 1 - i)) * (-1) ** i for i in range(N + 2)]


def Lt_exact(N):
    """L_tau in the Legendre-ORTHONORMAL basis (basis in which the matrix 2-norm is the L2 operator norm)."""
    # p' and trace in orthonormal Legendre: phi_j = sqrt((2j+1)/2) P_j
    n = N + 1
    A = mp.zeros(n)
    for j in range(n):
        for i in range(j - 1, -1, -2):                     # P_j' = sum (2i+1) P_i, i = j-1, j-3, ...
            A[i, j] = mp.sqrt(mp.mpf(2 * j + 1) / 2) * (2 * i + 1) / mp.sqrt(mp.mpf(2 * i + 1) / 2)
    ev = mp.matrix([mp.sqrt(mp.mpf(2 * j + 1) / 2) * (-1) ** j for j in range(n)])
    return A + ev * ev.T                                   # l^- = sum_j phi_j(-1) phi_j


def kummer_check(N):
    """Exact (rational) check of the simplicity proof of Prop 4.2: the Pade denominator Q_{N+1}(z) equals the
    terminating series 1F1(a; b; -z), a = -(N+1), b = -(2N+1), and y(z) = 1F1(a; b; -z) satisfies
    z y'' + (b + z) y' + a y = 0 (Kummer's equation in -z). Returns (series == pade_den, ODE residual == 0)."""
    from fractions import Fraction
    from math import factorial as fa
    a, b = -(N + 1), -(2 * N + 1)
    c, ck = [], Fraction(1)
    for k in range(N + 2):                                 # coefficient of z^k: (a)_k / ((b)_k k!) (-1)^k
        c.append(ck)
        ck = ck * (a + k) / ((b + k) * (k + 1)) * (-1)
    pade = [Fraction(fa(N + 1) * fa(2 * N + 1 - i), fa(2 * N + 1) * fa(i) * fa(N + 1 - i)) * (-1) ** i
            for i in range(N + 2)]
    d1 = [(k + 1) * c[k + 1] for k in range(N + 1)] + [Fraction(0)]
    d2 = [(k + 1) * d1[k + 1] for k in range(N)] + [Fraction(0), Fraction(0)]
    res = [(d2[k - 1] if k else 0) + b * d1[k] + (d1[k - 1] if k else 0) + a * c[k] for k in range(N + 2)]
    return c == pade, all(r == 0 for r in res)


ok = [kummer_check(N) for N in range(1, 41)]
check("Pade denominator Q_{N+1}(z) = 1F1(-(N+1); -(2N+1); -z) and satisfies z y'' + (b+z) y' + a y = 0 "
      "(exact rational arithmetic, N = 1..40)", all(s and o for s, o in ok))

print("    N | min Re(theta) | min gap | kappa2(S) opt-scaled | Henrici dep./||L||_F | min|theta_k+theta_j|")
kappas = {}
for N in list(range(1, 13)) + [16]:
    A = Lt_exact(N)
    E, ER = mp.eig(A)
    th = [E[i] for i in range(N + 1)]
    den = pade_den(N)
    resid = max(abs(mp.polyval(den[::-1], 2 * t)) / max(abs(c * (2 * t) ** i) for i, c in enumerate(den)) for t in th)
    # eigenvector condition number with unit 2-norm columns (optimal diagonal scaling within a factor sqrt(n))
    S = mp.matrix(ER)
    for j in range(N + 1):
        nrm = mp.norm(S[:, j])
        for i in range(N + 1):
            S[i, j] /= nrm
    sv = mp.svd_c(S, compute_uv=False)
    kap = sv[0] / sv[len(sv) - 1]
    kappas[N] = float(kap)
    fro2 = sum(abs(A[i, j]) ** 2 for i in range(N + 1) for j in range(N + 1))
    hen = mp.sqrt(max(fro2 - sum(abs(t) ** 2 for t in th), 0)) / mp.sqrt(fro2)
    gap = min(abs(th[i] - th[j]) for i in range(N + 1) for j in range(i))
    mind = min(abs(a + b) for a in th for b in th)
    minre = min(mp.re(t) for t in th)
    print(f"   {N:2d} | {float(minre):13.4f} | {float(gap):7.3f} | {float(kap):20.3e} | {float(hen):20.3f} | {float(mind):.3f}")
    check(f"N={N}: eigenvalues are roots of the Pade denominator Q_{N+1}(2 theta) (rel. residual {float(resid):.1e}), "
          f"Re theta > 0, simple", resid < 1e-25 and minre > 0 and gap > 1e-3)
    # similarity to the Chebyshev-coefficient L_tau used in the code (float64)
    if N <= 8:
        thc = np.sort_complex(np.linalg.eigvals(Ops(N).Lt))
        thm = np.sort_complex(np.array([complex(t) for t in th]))
        check(f"   Chebyshev-coefficient L_tau has the same spectrum ({np.abs(thc - thm).max():.1e})",
              np.abs(thc - thm).max() < 1e-8)
rate = (kappas[12] / kappas[4]) ** (1 / 8)
check(f"Rem 4.3: kappa2(S) grows geometrically, factor {rate:.2f} per degree (N = 4..12); "
      f"kappa(N=8) = {kappas[8]:.1e}, kappa(N=16) = {kappas[16]:.1e}", 1.5 < rate < 6)

print("== Prop 4.4: accuracy of the diagonalization-based Sylvester solve L X + nu X L^T = F (float64)")
print("    N | kappa2(S_cheb) | err diag, nu=1 | err diag, nu=100 | err Schur, nu=100")
for N in (1, 2, 4, 6, 8, 12, 16):
    L = Ops(N).Lt
    th, S = np.linalg.eig(L)
    Si = np.linalg.inv(S)
    T, Q = None, None
    try:
        from scipy.linalg import schur, solve_sylvester
        T, Q = schur(L, output="complex")
    except ImportError:
        pass
    errs = []
    for nu in (1.0, 100.0):
        F = rng.standard_normal((N + 1, N + 1))
        Xd = np.linalg.solve(np.kron(L, np.eye(N + 1)) + nu * np.kron(np.eye(N + 1), L), F.reshape(-1)).reshape(N + 1, N + 1)
        X = (S @ ((Si @ F @ Si.T) / (th[:, None] + nu * th[None, :])) @ S.T).real
        errs.append(np.abs(X - Xd).max() / np.abs(Xd).max())
    es = np.nan
    if T is not None:
        # Bartels-Stewart with the complex Schur form: T Y + nu Y T^T = Q^H F conj(Q), back substitution
        G = Q.conj().T @ F @ Q.conj()
        n = N + 1
        Y = np.zeros((n, n), complex)
        for k in range(n - 1, -1, -1):                      # rows bottom-up: (T_kk I + nu T^T) y_k = g_k - sum_{l>k} T_kl y_l
            rhs = G[k] - T[k, k + 1:] @ Y[k + 1:]
            Y[k] = np.linalg.solve(T[k, k] * np.eye(n) + nu * T, rhs)
        Xs = (Q @ Y @ Q.T).real
        es = np.abs(Xs - Xd).max() / np.abs(Xd).max()
    print(f"   {N:2d} | {np.linalg.cond(S):14.2e} | {errs[0]:14.1e} | {errs[1]:16.1e} | {es:.1e}")
    if N <= 8:
        check(f"N={N}: diagonalization solve accurate to {max(errs):.1e} (<= 1e-8 for N <= 8)", max(errs) < 1e-8)
    if T is not None:
        check(f"N={N}: Schur-form solve accurate to {es:.1e}", es < 1e-9)

print("== Rem 4.3 / Prop 4.5: tau-only (TDL) diagonalization vs two-sided (KFD) diagonalization and tau-Schur sweep;")
print("   (L (x) I + I (x) nu L) x = f, nu = 100, float64, relative error against a dense solve")
print("    N | err tau-only diag (TDL) | err two-sided diag (KFD) | err tau-Schur sweep (4.4)")
cmp_ok = True
for N in (2, 4, 8, 12, 16):
    L = Ops(N).Lt
    n = N + 1
    th, S = np.linalg.eig(L)
    Si = np.linalg.inv(S)
    G = 100.0 * L                                            # spatial operator of the tau-frozen slab
    F = rng.standard_normal((n, n))                          # rows: tau-degree, columns: spatial unknowns
    Xd = np.linalg.solve(np.kron(L, np.eye(n)) + np.kron(np.eye(n), G), F.reshape(-1)).reshape(n, n)
    Y = np.array([np.linalg.solve(th[k] * np.eye(n) + G, (Si @ F)[k]) for k in range(n)])
    e_tdl = np.abs((S @ Y).real - Xd).max() / np.abs(Xd).max()
    X2 = (S @ ((Si @ F @ Si.T) / (th[:, None] + 100.0 * th[None, :])) @ S.T).real
    e_kfd = np.abs(X2 - Xd).max() / np.abs(Xd).max()
    es = np.nan
    try:
        from scipy.linalg import schur
        T, Q = schur(L, output="complex")
        Gq = Q.conj().T @ F
        Ys = np.zeros((n, n), complex)
        for k in range(n - 1, -1, -1):                       # (T_kk I + G) y_k = g_k - sum_{l>k} T_kl y_l  (4.4)
            Ys[k] = np.linalg.solve(T[k, k] * np.eye(n) + G, Gq[k] - T[k, k + 1:] @ Ys[k + 1:])
        es = np.abs((Q @ Ys).real - Xd).max() / np.abs(Xd).max()
    except ImportError:
        pass
    print(f"   {N:2d} | {e_tdl:23.1e} | {e_kfd:24.1e} | {es:.1e}")
    if N >= 8:
        cmp_ok = cmp_ok and e_tdl < e_kfd
check("N >= 8: tau-only diagonalization (TDL) is more accurate than the two-sided one (KFD)", cmp_ok)

print("== Prop 4.5: stage diagonalization is exact for coefficients constant in tau (phi = 0)")
for kind, mach in (("burgers", None), ("euler", 0.05)):
    for N in (2, 5, 8):
        sl = make_slab(kind, N, 6, 20.0, mach, flux="rusanov", M=2 * N + 1, phi=0.0)
        d1 = np.abs(td_element_blocks(sl) - sl.Bd).max() / np.abs(sl.Bd).max()
        v = rng.standard_normal(sl.K * sl.b)
        x1, x0 = TDLine(sl)(v), prec_line(sl)(v)
        d2 = np.abs(x1 - x0).max() / np.abs(x0).max()
        check(f"{kind}, N={N}: TDJ block == exact block ({d1:.1e}); TDL solve == LINE solve ({d2:.1e})",
              d1 < 1e-11 and d2 < 1e-7)
finish()
