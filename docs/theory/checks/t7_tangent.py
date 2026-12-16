"""T7 checks, Section 2: exact tangent of the discrete slab residual.

  Prop 2.1  J = I (x) L_tau (x) I + sum_k Q_k (x) G(tau_k): the assembled analytic blocks reproduce the
            complex-step derivative of the nonlinear residual (Burgers, quasi-1D Euler with area source;
            Rusanov and frozen-|A| upwind fluctuations; collocated M = N and padded M = 2N+1), to round-off.
  Prop 2.1  the matrix-free sum-factorized tangent equals the assembled J v.
  Rem  2.2  a difference quotient has O(sqrt(eps)) error; the exact tangent has none.
  Prop 2.3  element-block assembly by sum factorization: per tau node the spatial factor G(tau_k) (size
            m(N+1)) is formed first; B_e = I (x) L_tau (x) I + sum_k Q_k (x) G_k; operation counts.
  Prop 2.4  exact differentiation of a Chebyshev EOS surrogate: d/d(rho, e) of a tensor Chebyshev series
            through the coefficient derivative (no differencing), chained into dF/dq, vs complex step.
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from t1_common import check, finish
from t7_common import make_slab, Slab, Euler, project_state, euler_state

rng = np.random.default_rng(11)
print("== Prop 2.1: analytic block Jacobian and sum-factorized tangent vs complex step")
for kind, mach in (("burgers", None), ("euler", 0.3), ("euler", 1e-3)):
    for flux in ("rusanov", "roe"):
        for N, M in ((1, 1), (2, 5), (4, 4), (4, 9), (6, 13)):
            sl = make_slab(kind, N, 5, 3.0, mach, flux=flux, M=M, phi=0.3)
            J = sl.dense()
            dU = rng.standard_normal(sl.U.shape)
            cs = (sl.residual(sl.U + 1e-30j * dU).imag / 1e-30).reshape(-1)
            ref = np.abs(cs).max()
            e1 = np.abs(cs - J @ dU.reshape(-1)).max() / ref
            e2 = np.abs(cs - sl.tangent(dU).reshape(-1)).max() / ref
            check(f"{kind:8s} M={mach} {flux:7s} N={N} pad M={M}: |J v - cs| = {e1:.1e}, |tangent - cs| = {e2:.1e}",
                  e1 < 1e-12 and e2 < 1e-12)

print("== Rem 2.2: difference-quotient J v (KINSOL default increment ~ sqrt(uround)) vs exact tangent")
sl = make_slab("euler", 4, 5, 3.0, 0.1, M=9, phi=0.3)
dU = rng.standard_normal(sl.U.shape)
ex = sl.tangent(dU)
sig = np.sqrt(np.finfo(float).eps) * np.linalg.norm(sl.U) / np.linalg.norm(dU)
dq = (sl.residual(sl.U + sig * dU) - sl.residual(sl.U)) / sig
err = np.abs(dq - ex).max() / np.abs(ex).max()
check(f"DQ relative error {err:.1e} (between 1e-10 and 1e-5: O(sqrt(eps)) scale), exact tangent: round-off",
      1e-10 < err < 1e-5)

print("== Prop 2.3: block structure B = I(x)L_tau(x)I + sum_k Q_k (x) G_k; operation counts")
for N, M in ((3, 3), (3, 7)):
    sl = make_slab("euler", N, 4, 2.0, 0.2, M=M)
    op = sl.op
    check(f"N={N}, M={M}: sum_k Q_k = I (Pi_N I_M is the identity on P_N): "
          f"{np.abs(op.Q.sum(0) - np.eye(N + 1)).max():.1e}", np.abs(op.Q.sum(0) - np.eye(N + 1)).max() < 1e-12)
    # columns of the element block from the tangent (L0-D route) equal the structured assembly
    i, b = 2, sl.b
    cols = np.zeros((b, b))
    for c in range(b):
        e = np.zeros((sl.K, b))
        e[i, c] = 1.0
        cols[:, c] = sl.tangent(e.reshape(sl.U.shape))[i].reshape(-1)
    d = np.abs(cols - sl.Bd[i]).max()
    check(f"N={N}, M={M}: structured assembly == tangent columns ({d:.1e})", d < 1e-12)
print("   flops per element (leading terms; m components, n = N+1, p = M+1 padded nodes):")
print("   residual / J v (sum factorization): 4 m p n (p + n) [transforms] + m^2 p^2 [pointwise A dq]")
print("   block by tangent columns: b * (J v);   structured: 2 m^2 p^2 n^2 + m^2 p n^4;   LU: 2/3 b^3")
print("     m  N  M |     J v | cols(tangent) | structured |    LU(b) | struct/LU")
for m, N in ((3, 2), (3, 4), (3, 8), (13, 2), (13, 4), (13, 6)):
    n, p = N + 1, 2 * N + 2
    b = m * n * n
    jv = 4 * m * p * n * (p + n) + m * m * p * p
    st = 2 * m * m * p * p * n * n + m * m * p * n ** 4
    lu = 2 * b ** 3 / 3
    print(f"    {m:2d} {N:2d} {p-1:2d} | {jv:7.1e} | {b*jv:13.1e} | {st:10.1e} | {lu:8.1e} | {st/lu:6.3f}")

print("== Prop 2.4: exact derivative of a Chebyshev EOS surrogate (coefficient derivative)")
# surrogate p(rho, e) = sum c_ij T_i(x) T_j(y), x, y affine in rho, e on a box; here the coefficients are the
# degree-8 tensor interpolant of the ideal gas p = (g-1) rho e times a smooth non-ideal factor.
g = 1.4
box = np.array([[0.5, 1.6], [1.0, 3.2]])
xs = np.cos(np.pi * np.arange(9) / 8)
R = 0.5 * (box[0, 0] + box[0, 1]) + 0.5 * (box[0, 1] - box[0, 0]) * xs
Eg = 0.5 * (box[1, 0] + box[1, 1]) + 0.5 * (box[1, 1] - box[1, 0]) * xs
Pv = (g - 1) * R[:, None] * Eg[None, :] * (1 + 0.1 * np.tanh(R[:, None] - 1) * np.sin(Eg[None, :]))
W = np.linalg.inv(C.chebvander(xs, 8))
coef = W @ Pv @ W.T
dcx = C.chebder(coef, axis=0) * 2 / (box[0, 1] - box[0, 0])
dcy = C.chebder(coef, axis=1) * 2 / (box[1, 1] - box[1, 0])


def to_ref(v, k):
    return (2 * v - box[k, 0] - box[k, 1]) / (box[k, 1] - box[k, 0])


def p_sur(rho, e):
    return C.chebval2d(to_ref(rho, 0), to_ref(e, 1), coef)


def flux(q):
    rho, mom, E = q
    u = mom / rho
    p = p_sur(rho, E / rho - 0.5 * u * u)
    return np.array([mom, mom * u + p, u * (E + p)])


def flux_jac(q):
    rho, mom, E = q
    u = mom / rho
    e = E / rho - 0.5 * u * u
    x, y = to_ref(rho, 0), to_ref(e, 1)
    p, pr, pe = C.chebval2d(x, y, coef), C.chebval2d(x, y, dcx), C.chebval2d(x, y, dcy)
    de = np.array([(-E / rho + u * u) / rho, -u / rho, 1 / rho])          # de/dq
    dp = pr * np.array([1.0, 0, 0]) + pe * de
    du = np.array([-u / rho, 1 / rho, 0.0])
    return np.array([[0, 1, 0], mom * du + u * np.array([0, 1.0, 0]) + dp,
                     du * (E + p) + u * (np.array([0, 0, 1.0]) + dp)])


worst = 0.0
for _ in range(50):
    rho, u, e = rng.uniform(0.6, 1.5), rng.uniform(-0.5, 0.5), rng.uniform(1.2, 3.0)
    q = np.array([rho, rho * u, rho * (e + 0.5 * u * u)])
    Jc = np.array([flux(q + 1e-30j * np.eye(3)[k]).imag / 1e-30 for k in range(3)]).T
    worst = max(worst, np.abs(Jc - flux_jac(q)).max())
check(f"dF/dq through the surrogate's coefficient derivatives vs complex step: {worst:.1e}", worst < 1e-12)
finish()
