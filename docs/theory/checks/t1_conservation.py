"""T1 checks, Section 3 and Section 6.2: conservation with interpolated (CGL-collocated) terms.

Verifies (NumPy, float64; nonlinear slabs solved by Newton to ~1e-14):
  Prop 3.3 / 6.5(a)  element balance of the space-time Burgers slab with Rusanov fluctuations:
        (ds/2) int [u_i(xi,1) - u_i^prev(xi,1)] dxi
          + (dt/2) sum_k w^CC_k [Fhat_{i+1/2}(tau_k) - Fhat_{i-1/2}(tau_k)] = 0
        with Fhat = f(u_L) + D^- = f(u_R) - D^+ evaluated pointwise at CGL tau-nodes and w^CC the
        Clenshaw-Curtis weights; hence sum_i int u_i is conserved to solver tolerance.
  Prop 6.5(a') time-only: y(1) - y0 = (h/2) sum_k w^CC_k g(y(tau_k)) exactly, != (h/2) int g(y)
  Prop 3.4  path-conservative toy system with c^T B == 0: c^T q conserved, single components not
  Rem  3.5  evaluating the conservative part int f'(psi) psi' by an inexact quadrature breaks
            conservation (the exact flux difference must be used)
  Prop 6.6(c)  consistency error ||I_N g - Pi_N g||_{L2(K)} = O(h^{N+1}) (and spectral in N);
            Clenshaw-Curtis integration error int (I_N g - g) = O(h^{N+2}) (N odd), O(h^{N+3}) (N even);
            Chebyshev truncation does not preserve integrals of products (O(1) defect at N = 1)
"""
import numpy as np
from t1_common import check, finish, cgl, vander, dmat, lift, mass, int_T, leg_proj_matrix, gauss

rng = np.random.default_rng(11)


def cc_weights(N):
    return np.linalg.solve(vander(N).T, int_T(N))


class Slab:
    """Generic scalar/system space-time slab residual (scaled by dt/2), periodic, uniform mesh."""

    def __init__(self, N, K, m, nu, flux, Bfun, fluct):
        self.N, self.K, self.m, self.nu = N, K, m, nu
        self.flux, self.Bfun, self.fluct = flux, Bfun, fluct
        self.V = vander(N)
        self.W = np.linalg.inv(self.V)
        self.D = dmat(N)
        self.lp, self.lm = lift(N, 1), lift(N, -1)
        n1 = N + 1
        self.one, self.alt = np.ones(n1), (-1.0) ** np.arange(n1)
        self.Lt = self.D + np.outer(self.lm, self.alt)

    def fluxes(self, U):
        """pointwise numerical fluxes at tau nodes: Dm[i] at face i+1/2 (to element i), Dp[i] at face i-1/2."""
        K, V = self.K, self.V
        uR = np.einsum("kj,ecji,i->eck", V, U, self.one)   # u_i(xi=+1, tau_k)
        uL = np.einsum("kj,ecji,i->eck", V, U, self.alt)   # u_i(xi=-1, tau_k)
        Dm = np.zeros_like(uR)
        Dp = np.zeros_like(uR)
        for i in range(K):
            for k in range(self.N + 1):
                dm, dp = self.fluct(uR[i, :, k], uL[(i + 1) % K, :, k])
                Dm[i, :, k] += dm
                Dp[(i + 1) % K, :, k] += dp
        return uR, uL, Dm, Dp

    def residual(self, Uf, P):
        K, m, N = self.K, self.m, self.N
        U = Uf.reshape(K, m, N + 1, N + 1)
        V, W, D = self.V, self.W, self.D
        uR, uL, Dm, Dp = self.fluxes(U)
        R = np.zeros_like(U)
        for i in range(K):
            Un = np.einsum("kj,cji,li->ckl", V, U[i], V)              # nodal (tau_k, xi_l)
            dUn = np.einsum("kj,cji,ai,la->ckl", V, U[i], D, V)        # nodal d/dxi
            F = self.flux(Un)
            NC = np.einsum("dckl,ckl->dkl", self.Bfun(Un), dUn) if self.Bfun else 0 * F
            for c in range(m):
                Fc = W @ F[c] @ W.T
                NCc = W @ NC[c] @ W.T
                R[i, c] = (self.Lt @ U[i, c] - np.outer(self.lm, self.one @ P[i, c])
                           + self.nu * (Fc @ D.T + NCc
                                        + np.outer(W @ Dm[i, c], self.lp) + np.outer(W @ Dp[i, c], self.lm)))
        return R.ravel()

    def solve(self, P):
        U = np.zeros_like(P)
        for e in range(self.K):                    # initial guess: previous trace, constant in time
            for c in range(self.m):
                U[e, c, 0, :] = self.one @ P[e, c]
        x = U.ravel().copy()
        for it in range(30):
            r = self.residual(x, P)
            if np.linalg.norm(r) < 1e-13:
                break
            J = np.empty((len(x), len(x)))
            eps = 1e-7
            for j in range(len(x)):
                xp = x.copy()
                xp[j] += eps
                J[:, j] = (self.residual(xp, P) - r) / eps
            x -= np.linalg.solve(J, r)
        return x.reshape(P.shape), np.linalg.norm(self.residual(x, P))


def project_initial(N, K, m, funcs):
    gx, gw = gauss(20)
    Vg = vander(N, gx)
    Mi = np.linalg.inv(mass(N))
    P = np.zeros((K, m, N + 1, N + 1))
    for i in range(K):
        s = (i + 0.5 * (1 + gx)) / K
        for c in range(m):
            P[i, c, 0, :] = Mi @ (Vg.T @ (gw * funcs[c](s)))
    return P


# ------------------------------------------------------------------ Burgers slab
print("== Prop 3.3 / 6.5(a): Burgers space-time slabs, Rusanov, CFL 2, smooth data")
fb = lambda u: 0.5 * u * u


def rus_burgers(a, b):
    s = max(abs(a[0]), abs(b[0]))
    h = 0.5 * (fb(b) - fb(a))
    return h - 0.5 * s * (b - a), h + 0.5 * s * (b - a)


for N in (2, 3):
    K = 8
    ds = 1.0 / K
    dt = 2.0 * ds / 0.7          # CFL 2 w.r.t. max|u| = 0.7; t_end < breaking time 1/(0.4 pi)
    S = Slab(N, K, 1, dt / ds, lambda Un: fb(Un), None, rus_burgers)
    P = project_initial(N, K, 1, [lambda s: 0.5 + 0.2 * np.sin(2 * np.pi * s)])
    w = cc_weights(N)
    mass0 = sum(ds / 2 * int_T(N) @ (S.one @ P[i, 0]) for i in range(K))
    worst_bal = 0.0
    for slab in range(2):
        U, res = S.solve(P)
        uR, uL, Dm, Dp = S.fluxes(U)
        for i in range(K):
            Fhat_r = fb(uR[i, 0]) + Dm[i, 0]                 # at face i+1/2
            Fhat_l = fb(uR[(i - 1) % K, 0]) + Dm[(i - 1) % K, 0]  # at face i-1/2 (seen from i-1)
            Fhat_l2 = fb(uL[i, 0]) - Dp[i, 0]                # same flux from the right side
            bal = (ds / 2 * int_T(N) @ (S.one @ U[i, 0] - S.one @ P[i, 0])
                   + dt / 2 * w @ (Fhat_r - Fhat_l))
            worst_bal = max(worst_bal, abs(bal), np.abs(Fhat_l - Fhat_l2).max())
        P = U
    mass1 = sum(ds / 2 * int_T(N) @ (S.one @ P[i, 0]) for i in range(K))
    check(f"N={N}: element balance with Clenshaw-Curtis-integrated single-valued flux "
          f"(max defect {worst_bal:.1e}, Newton residual {res:.1e})", worst_bal < 1e-12)
    check(f"N={N}: sum_i int u_i conserved over 2 slabs (|change| = {abs(mass1-mass0):.1e})", abs(mass1 - mass0) < 1e-12)

# ------------------------------------------------------------------ time-only identity
print("== Prop 6.5(a'): time slab y' = g(y) with CGL collocation")
for N in (1, 2, 3, 4, 5):
    V = vander(N)
    W = np.linalg.inv(V)
    Lt = dmat(N) + np.outer(lift(N, -1), (-1.0) ** np.arange(N + 1))
    lm = lift(N, -1)
    g = lambda y: -y ** 3 + np.sin(y)
    dg = lambda y: -3 * y ** 2 + np.cos(y)
    h, y0 = 0.7, 1.3
    c = np.zeros(N + 1)
    c[0] = y0
    for _ in range(50):
        r = Lt @ c - lm * y0 - h / 2 * (W @ g(V @ c))
        c -= np.linalg.solve(Lt - h / 2 * W @ np.diag(dg(V @ c)) @ V, r)
    y1 = c.sum()
    cc = h / 2 * cc_weights(N) @ g(V @ c)
    gx, gw = gauss(40)
    exact_int = h / 2 * gw @ g(np.polynomial.chebyshev.chebval(gx, c))
    check(f"N={N}: y(1)-y0 == (h/2) sum w_CC g(y(tau_k)) (diff {abs(y1-y0-cc):.1e}); "
          f"differs from (h/2) int g(y) by {abs(y1-y0-exact_int):.1e}",
          abs(y1 - y0 - cc) < 1e-14 and abs(y1 - y0 - exact_int) > 1e-12)

# ------------------------------------------------------------------ nonconservative toy system
print("== Prop 3.4: path-conservative system with c^T B == 0, c = (1, 1)")
# a_t + (a^2/2)_s + g b_s = 0,  b_t + (b^2/2)_s - g b_s = 0,  g = a b / 4
gq_x, gq_w = gauss(3)
sig, wsig = 0.5 * (gq_x + 1), 0.5 * gq_w
ft = lambda Q: np.stack([0.5 * Q[0] ** 2, 0.5 * Q[1] ** 2])


def Bt(Q):
    g = Q[0] * Q[1] / 4
    z = np.zeros_like(g)
    return np.array([[z, g], [z, -g]])


def fluct_toy(qL, qR):
    dq = qR - qL
    pathB = np.zeros(2)
    for s_, w_ in zip(sig, wsig):
        psi = qL + s_ * dq
        g = psi[0] * psi[1] / 4
        pathB += w_ * np.array([g * dq[1], -g * dq[1]])
    lam = lambda q: max(abs(q[0]), abs(q[1] - q[0] * q[1] / 4))
    s = max(lam(qL), lam(qR))
    tot = ft(qR) - ft(qL) + pathB               # conservative part: exact flux difference
    return 0.5 * (tot - s * dq), 0.5 * (tot + s * dq)


N, K = 2, 6
ds = 1.0 / K
dt = 1.0 * ds
S = Slab(N, K, 2, dt / ds, ft, Bt, fluct_toy)
P = project_initial(N, K, 2, [lambda s: 1 + 0.4 * np.sin(2 * np.pi * s), lambda s: 0.8 + 0.3 * np.cos(2 * np.pi * s)])
tot = lambda P: np.array([sum(ds / 2 * int_T(N) @ (S.one @ P[i, c]) for i in range(K)) for c in range(2)])
m0 = tot(P)
for _ in range(2):
    P, res = S.solve(P)
m1 = tot(P)
check(f"c^T q = a + b conserved (|change| {abs((m1-m0).sum()):.1e}, Newton residual {res:.1e})",
      abs((m1 - m0).sum()) < 1e-12)
check(f"individual components not conserved (change in a: {m1[0]-m0[0]:.2e})", abs(m1[0] - m0[0]) > 1e-6)

# ------------------------------------------------------------------ Rem 3.5: inexact conservative part
print("== Rem 3.5: conservative part by inexact path quadrature breaks conservation")
f4 = lambda u: u ** 4 / 4
N, K = 3, 5
V = vander(N)
W = np.linalg.inv(V)
Dd = dmat(N)
lp, lm = lift(N, 1), lift(N, -1)
U = rng.standard_normal((K, N + 1))
uR, uL = U.sum(1), U @ (-1.0) ** np.arange(N + 1)
for label, exact in (("exact flux difference", True), ("1-point Gauss of f'(psi)psi'", False)):
    tot_ = 0.0
    for i in range(K):
        dF = Dd @ (W @ f4(V @ U[i]))

        def fl(a, b):
            q = f4(b) - f4(a) if exact else ((a + b) / 2) ** 3 * (b - a)
            s = max(abs(a) ** 3, abs(b) ** 3)
            return 0.5 * (q - s * (b - a)), 0.5 * (q + s * (b - a))
        Dm, _ = fl(uR[i], uL[(i + 1) % K])
        _, Dp = fl(uR[(i - 1) % K], uL[i])
        tot_ += int_T(N) @ (-(dF + lp * Dm + lm * Dp))
    if exact:
        check(f"{label}: d/dt sum int u = {tot_:.1e}", abs(tot_) < 1e-12)
    else:
        check(f"{label}: d/dt sum int u = {tot_:.3e} != 0", abs(tot_) > 1e-6)

# ------------------------------------------------------------------ (c) consistency error orders
print("== Prop 6.6(c): I_N g - Pi_N g, Clenshaw-Curtis error, truncation defect")
gfun = lambda s: np.exp(s) * np.sin(3 * s) + 1 / (1.5 + s)
gx, gw = gauss(40)
for N in (1, 2, 3, 4, 5):
    errs, cce = [], []
    hs = [0.1, 0.05, 0.025, 0.0125] if N <= 3 else [0.4, 0.2, 0.1, 0.05]
    for h in hs:
        xs = 0.1 + h / 2 * (1 + cgl(N))
        cI = np.linalg.solve(vander(N), gfun(xs))
        xg = 0.1 + h / 2 * (1 + gx)
        cP = np.linalg.solve(mass(N), vander(N, gx).T @ (gw * gfun(xg)))
        d = np.polynomial.chebyshev.chebval(gx, cI - cP)
        errs.append(np.sqrt(h / 2 * gw @ d ** 2))
        cce.append(abs(h / 2 * (int_T(N) @ cI - gw @ gfun(xg))))
    r = [np.log2(errs[k] / errs[k + 1]) for k in range(3)]
    rc = [np.log2(cce[k] / cce[k + 1]) for k in range(3)]
    ecc = N + 2 if N % 2 else N + 3
    print(f"   N={N}: ||I_N g - Pi_N g|| rates {np.round(r, 2)}, CC integration error rates {np.round(rc, 2)}")
    check(f"N={N}: ||I_N g - Pi_N g||_L2(K) = O(h^(N+1)+1/2)... observed {r[-1]:.2f} (expect N+1.5 = {N+1.5} "
          f"in absolute L2 on an element of length h)", abs(r[-1] - (N + 1.5)) < 0.4)
    check(f"N={N}: Clenshaw-Curtis error O(h^{ecc}) observed {rc[-1]:.2f}", abs(rc[-1] - ecc) < 0.3)
# spectral decay in N on the fixed reference element
sp_err = []
for N in range(2, 17, 2):
    cI = np.linalg.solve(vander(N), gfun(0.6 * cgl(N)))
    cP = np.linalg.solve(mass(N), vander(N, gx).T @ (gw * gfun(0.6 * gx)))
    sp_err.append(np.sqrt(gw @ np.polynomial.chebyshev.chebval(gx, cI - cP) ** 2))
print("   spectral decay ||I_N g - Pi_N g|| on [-1,1], N=2..16:", [f"{e:.1e}" for e in sp_err])
check("I_N g - Pi_N g decays geometrically in N for analytic g", sp_err[-1] < 1e-8 * sp_err[0])
# truncation defect of products
for N in (1, 5, 12):
    a = rng.standard_normal(N + 1)            # generic (non-decaying) coefficients: worst case
    b = rng.standard_normal(N + 1)
    full = np.polynomial.chebyshev.chebmul(a, b)
    ex = int_T(2 * N) @ np.pad(full, (0, 2 * N + 1 - len(full)))
    tr = int_T(N) @ full[: N + 1]
    pr = int_T(N) @ (leg_proj_matrix(2 * N, N) @ np.pad(full, (0, 2 * N + 1 - len(full))))
    check(f"N={N:2d}: |int trunc(ab) - int ab| = {abs(tr-ex):.2e} (nonzero), |int Pi_N(ab) - int ab| = {abs(pr-ex):.1e}",
          abs(pr - ex) < 1e-13 and abs(tr - ex) > 1e-10)
finish()
