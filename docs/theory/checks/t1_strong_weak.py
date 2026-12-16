"""T1 checks, Section 2.4-2.5: strong vs weak form; what "quadrature-free" means.

Verifies:
  Prop 2.6  strong-form residual (2.3) and the weak (integrated-by-parts, upwind-in-time) form with
            the same interpolated flux and the same single-valued numerical flux give identical
            Galerkin moments: G_weak = (M x M) R_strong, Burgers + Rusanov on a random space-time
            state with random neighbours and random previous slab, N = 1..8 (to round-off).
            Weak integrals are evaluated by high-order Gauss-Legendre quadrature (exact for the
            polynomial integrands), i.e. independently of the coefficient-space strong form.
  Rem  2.7  int I_N(f) phi (exact) != Clenshaw-Curtis applied to f phi: the scheme is not a
            quadrature rule in disguise.
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from t1_common import check, finish, vander, dmat, lift, mass, gauss, cgl, int_T

rng = np.random.default_rng(5)
f = lambda u: 0.5 * u * u


def rus(a, b):
    s = np.maximum(np.abs(a), np.abs(b))
    h = 0.5 * (f(b) - f(a))
    return h - 0.5 * s * (b - a), h + 0.5 * s * (b - a)


print("== Prop 2.6: strong form == weak form (Burgers, Rusanov, random state)")
for N in range(1, 9):
    n1 = N + 1
    V = vander(N)
    W = np.linalg.inv(V)
    D = dmat(N)
    lp, lm = lift(N, 1), lift(N, -1)
    one, alt = np.ones(n1), (-1.0) ** np.arange(n1)
    nu = 0.7
    U, UL, UR, Prev = (rng.standard_normal((n1, n1)) for _ in range(4))   # [tau][xi]
    # traces at CGL tau nodes
    uR = V @ U @ one          # u(+1, tau_k)
    uL = V @ U @ alt          # u(-1, tau_k)
    nbR = V @ UR @ alt        # right neighbour at its xi = -1
    nbL = V @ UL @ one        # left neighbour at its xi = +1
    Dm, _ = rus(uR, nbR)      # face i+1/2
    _, Dp = rus(nbL, uL)      # face i-1/2
    FhR = f(uR) + Dm          # single-valued numerical fluxes at tau nodes
    FhL = f(uL) - Dp
    Fc = W @ f(V @ U @ V.T) @ W.T          # I_N f, coefficients [tau][xi]
    prev = one @ Prev                      # previous slab at tau=+1, xi-coefficients
    # strong form (2.3), coefficients
    Rs = (D @ U + np.outer(lm, alt @ U - prev)
          + nu * (Fc @ D.T + np.outer(W @ Dm, lp) + np.outer(W @ Dp, lm)))
    # weak form by Gauss quadrature (exact for these polynomial integrands)
    gx, gw = gauss(2 * N + 4)
    Tg = C.chebvander(gx, N)                        # T_a(g)
    dTg = C.chebvander(gx, N) @ D                   # T_a'(g): coefficients of T_a' = D e_a
    ev = lambda Cf: Tg @ Cf @ Tg.T                  # values on Gauss grid [tau_q][xi_p]
    u_g, F_g = ev(U), ev(Fc)
    G = np.zeros((n1, n1))                          # moments [b (tau test)][a (xi test)]
    wq = np.outer(gw, gw)
    u_end = C.chebvander(gx, N) @ (one @ U)          # u(xi, +1) at Gauss xi
    p_g = C.chebvander(gx, N) @ prev
    FhR_g = C.chebvander(gx, N) @ (W @ FhR)          # I^tau Fhat at Gauss tau
    FhL_g = C.chebvander(gx, N) @ (W @ FhL)
    for b in range(n1):
        for a in range(n1):
            vt, vx = Tg[:, b], Tg[:, a]
            dvt, dvx = dTg[:, b], dTg[:, a]
            time = (-np.sum(wq * np.outer(dvt, vx) * u_g)
                    + gw @ (vx * (1.0 * u_end - (-1.0) ** b * p_g)))
            space = (-np.sum(wq * np.outer(vt, dvx) * F_g)
                     + gw @ (vt * (1.0 * FhR_g - (-1.0) ** a * FhL_g)))
            G[b, a] = time + nu * space
    M = mass(N)
    diff = np.abs(G - M @ Rs @ M).max() / np.abs(G).max()
    check(f"N={N}: weak moments == (M x M) strong coefficients (rel. diff {diff:.1e})", diff < 1e-12)

print("== Rem 2.7: exact integration of the interpolant is not Clenshaw-Curtis quadrature")
g = lambda x: np.exp(np.sin(2 * x))
for N in (2, 4, 8):
    x = cgl(N)
    V = vander(N)
    wcc = np.linalg.solve(V.T, int_T(N))
    fI = np.linalg.solve(V, g(x))                     # I_N g
    # CC on N+1 CGL nodes is exact to degree N (odd N) / N+1 (even N): the two coincide when
    # deg(phi) <= exactness - N (e.g. phi = 1: the cell mean, cf. Prop 3.3) and differ otherwise.
    ex = N + 1 if N % 2 == 0 else N
    for j in (0, N - 1, N):
        phi = np.zeros(N + 1)
        phi[j] = 1.0
        prod = C.chebmul(fI, phi)
        exact_int = int_T(len(prod) - 1) @ prod
        cc = wcc @ (g(x) * C.chebval(x, phi))
        same = j <= ex - N
        check(f"N={N}, phi=T_{j}: int I_N(g) phi = {exact_int:+.6f} vs CC(g phi) = {cc:+.6f} "
              f"({'coincide' if same else 'differ'} as predicted)",
              (abs(exact_int - cc) < 1e-13) if same else (abs(exact_int - cc) > 1e-6))
finish()
