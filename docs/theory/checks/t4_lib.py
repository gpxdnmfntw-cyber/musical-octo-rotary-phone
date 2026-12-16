"""Shared helpers for the T4 checks: time-DG slab solver (Python reference) and PKE data.

Not part of the C++ build.  The slab solver implements, for u' = f(t,u) on a slab [t0,t0+h],
the upwind DG(N) method in three quadrature variants (see T4, Section 5.4):

  'radau' : f evaluated at the N+1 right-Radau nodes, test = Lagrange polynomials on those nodes
            (algebraically identical to Radau IIA with N+1 stages),
  'cgl'   : u in Lagrange basis on the N+1 Chebyshev-Gauss-Lobatto nodes, f(u) collocated at the
            same nodes and interpolated (the T1 design), exact Legendre/Lagrange integration,
  'gauss' : u on CGL nodes, but f(t,u(t)) integrated against the test functions with an
            M-point Gauss-Legendre rule (M large => "exact" integration, no aliasing).
"""
import numpy as np
from numpy.polynomial import legendre as npleg

# ---- Keepin-type six-group data for thermal U-235 (illustrative, TEST ONLY) -------------------
# Keepin, "Physics of Nuclear Kinetics" (1965) tabulates six-group fits of this kind; the numbers
# below are the commonly reproduced thermal-fission U-235 set.  [to verify against the source]
BETA_I = np.array([0.000215, 0.001424, 0.001274, 0.002568, 0.000748, 0.000273])
LAM_I = np.array([0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01])
BETA = BETA_I.sum()


def cgl_nodes(N):
    """Chebyshev-Gauss-Lobatto nodes on [0,1], ascending (N>=1)."""
    if N == 0:
        return np.array([1.0])
    return 0.5 * (1 - np.cos(np.pi * np.arange(N + 1) / N))


def radau_nodes(N):
    """Right Radau nodes on [0,1]: N+1 nodes, last one = 1 (zeros of P_{N+1}-P_N shifted)."""
    c = np.zeros(N + 2)
    c[N + 1] = 1.0
    c[N] = -1.0
    r = np.sort(npleg.legroots(c).real)
    return 0.5 * (r + 1)


def lagrange_matrices(nodes):
    """Return (D, Mass, A, l0, Dval) for Lagrange basis on `nodes` in [0,1]:
       D_ij = l_j'(x_i); Mass_ij = int l_i l_j; A_ij = int l_i l_j' ; l0_i = l_i(0)."""
    n = len(nodes)
    # use barycentric / monomial-free approach via Legendre-Vandermonde on [0,1]
    x = nodes
    V = npleg.legvander(2 * x - 1, n - 1)  # V[i,k] = P_k(2x_i-1)
    Vinv = np.linalg.inv(V)  # coefficients of l_j: columns of Vinv
    # derivative of P_k(2x-1) = 2 P_k'(2x-1)
    Vd = np.zeros_like(V)
    for k in range(n):
        ck = np.zeros(k + 1)
        ck[k] = 1
        Vd[:, k] = 2 * npleg.legval(2 * x - 1, npleg.legder(ck)) if k > 0 else 0.0
    D = Vd @ Vinv
    # Mass: int_0^1 P_j(2x-1)P_k(2x-1) dx = delta/(2k+1)
    G = np.diag(1.0 / (2 * np.arange(n) + 1))
    Mass = Vinv.T @ G @ Vinv
    # A_ij = int l_i l_j' : l_j' = sum_m D_mj l_m  => A = Mass @ D
    A = Mass @ D
    V0 = npleg.legvander(np.array([-1.0]), n - 1)[0]
    l0 = V0 @ Vinv
    return D, Mass, A, l0


def gauss_rule(M):
    xg, wg = npleg.leggauss(M)
    return 0.5 * (xg + 1), 0.5 * wg


def lagrange_eval(nodes, xq):
    n = len(nodes)
    V = npleg.legvander(2 * nodes - 1, n - 1)
    Vq = npleg.legvander(2 * xq - 1, n - 1)
    return Vq @ np.linalg.inv(V)  # [q, j] = l_j(xq)


class SlabDG:
    """Upwind time-DG(N) slab solver for u' = f(t,u), m components.
    f(t, u) must work with complex u (complex-step Jacobian).  Jacobian by complex step."""

    def __init__(self, N, variant="cgl", M=None):
        self.N, self.variant = N, variant
        if variant == "radau":
            self.nodes = radau_nodes(N)
        else:
            self.nodes = cgl_nodes(N) if N > 0 else np.array([1.0])
        n = self.nodes
        if N == 0:
            self.D = np.zeros((1, 1)); self.Mass = np.ones((1, 1)); self.A = np.zeros((1, 1)); self.l0 = np.ones(1)
        else:
            self.D, self.Mass, self.A, self.l0 = lagrange_matrices(n)
        if variant == "radau":
            self.w = self._radau_weights()
        self.nonpoly = None
        if variant in ("gauss", "exact"):
            # 'exact' = exact Galerkin: Gauss rule with M >= (3N+1)/2 is exact for the bilinear terms; we take
            # a generous default.  'gauss' with a user M (e.g. N+1) is a deliberately under-integrated variant.
            M = M or ((3 * N + 8) if variant == "exact" else (N + 12))
            self.xq, self.wq = gauss_rule(M)
            self.Lq = lagrange_eval(self.nodes, self.xq) if N > 0 else np.ones((M, 1))
            self.Aq = self.A
        self.nit = 0

    def _radau_weights(self):
        # weights of the right-Radau rule with these nodes: exact for P_{2N}; w_i = int l_i
        # (l_i integral) = row sums of Mass
        return self.Mass.sum(axis=1)

    def residual(self, U, t0, h, f, uprev, E=None):
        """U: (N+1, m). Return residual array of same shape (in units of 'time-integrated f')."""
        N, m = self.N, U.shape[1]
        tn = t0 + h * self.nodes
        jump = self.l0 @ U - uprev  # (m,)
        Ev = np.ones(m) if E is None else np.asarray(E)  # diagonal 'mass' multiplying u' (E_i=0: algebraic row)
        if self.variant == "radau":
            F = np.array([f(tn[j], U[j]) for j in range(N + 1)])
            # w_i (u'(c_i) - f) h  + l_i(0) jump   (u' in slab-scaled variable: D U ; f scaled by h)
            return self.w[:, None] * (Ev * (self.D @ U) - h * F) + self.l0[:, None] * (Ev * jump)[None, :]
        if self.variant == "cgl":
            F = np.array([f(tn[j], U[j]) for j in range(N + 1)])
            return Ev * (self.A @ U) - h * (self.Mass @ F) + self.l0[:, None] * (Ev * jump)[None, :]
        if self.variant in ("gauss", "exact"):
            Uq = self.Lq @ U
            tq = t0 + h * self.xq
            if self.nonpoly is None:
                Fq = np.array([f(tq[q], Uq[q]) for q in range(len(self.xq))])
            else:
                # non-polynomial scalar term g(t,u): interpolate at the padding nodes, then exact product
                g, pad = self.nonpoly
                Up = lagrange_eval(self.nodes, pad) @ U
                gv = np.array([g(t0 + h * pad[k], Up[k]) for k in range(len(pad))])
                Gq = lagrange_eval(pad, self.xq) @ gv
                Fq = np.array([f(tq[q], Uq[q], Gq[q]) for q in range(len(self.xq))])
            # int l_i f dt (scaled by h later) = sum_q w_q l_i(x_q) F_q
            rhs = (self.Lq * self.wq[:, None]).T @ Fq
            return Ev * (self.A @ U) - h * rhs + self.l0[:, None] * (Ev * jump)[None, :]
        raise ValueError

    def solve_slab(self, t0, h, f, uprev, guess=None, tol=1e-14, maxit=40, E=None):
        m = len(uprev)
        U = np.tile(uprev, (self.N + 1, 1)) if guess is None else guess.copy()
        for it in range(maxit):
            r = self.residual(U, t0, h, f, uprev, E)
            nr = np.max(np.abs(r))
            scale = max(1.0, np.max(np.abs(uprev)))
            if nr < tol * scale * max(1.0, h):
                break
            # complex-step Jacobian
            n = U.size
            J = np.zeros((n, n))
            eps = 1e-30
            for k in range(n):
                Uc = U.astype(complex)
                Uc.flat[k] += 1j * eps
                J[:, k] = self.residual(Uc, t0, h, f, uprev, E).ravel().imag / eps
            dU = np.linalg.solve(J, -r.ravel())
            U = U + dU.reshape(U.shape)
        self.nit = it
        return U

    def end_derivative(self, U, h):
        """du/dt at the slab end (s=1), from the nodal values (CGL: last node is s=1)."""
        if self.N == 0:
            return np.zeros(U.shape[1])
        L = lagrange_matrices(self.nodes)[0]
        return (L[-1] @ U) / h

    def evaluate(self, U, s):
        """Evaluate slab polynomial at s in [0,1] (array)."""
        L = lagrange_eval(self.nodes, np.atleast_1d(s)) if self.N > 0 else np.ones((len(np.atleast_1d(s)), 1))
        return L @ U

    def march(self, f, u0, tgrid, E=None):
        u = np.array(u0, dtype=float)
        ends, slabs = [u.copy()], []
        for a, b in zip(tgrid[:-1], tgrid[1:]):
            U = self.solve_slab(a, b - a, f, u, E=E)
            slabs.append(U)
            u = self.evaluate(U, 1.0)[0]
            ends.append(u.copy())
        return np.array(ends), slabs


def observed_orders(hs, errs):
    return [np.log(errs[i] / errs[i + 1]) / np.log(hs[i] / hs[i + 1]) for i in range(len(hs) - 1)]


# ---- PKE right-hand side in scaled precursor variable d_i = Lambda c_i ---------------------------
def pke_rhs_factory(Lam, rho_fun, beta_i=BETA_I, lam_i=LAM_I, q=0.0):
    """u = (n, d_1..d_G). n' = ((rho-beta) n + sum lam_i d_i)/Lam + q ; d_i' = beta_i n - lam_i d_i."""
    beta = beta_i.sum()

    def f(t, u):
        n, d = u[0], u[1:]
        out = np.empty_like(u)
        out[0] = ((rho_fun(t, u) - beta) * n + np.sum(lam_i * d)) / Lam + q
        out[1:] = beta_i * n - lam_i * d
        return out
    return f


def pke_equilibrium(n0=1.0, beta_i=BETA_I, lam_i=LAM_I):
    return np.concatenate([[n0], beta_i * n0 / lam_i])


def pad_nodes(kind, M):
    """Node sets on [0,1] used for padded interpolation of non-polynomial terms."""
    if kind == "cgl":
        return cgl_nodes(M - 1)
    if kind == "gauss":
        return gauss_rule(M)[0]
    if kind == "radau":
        return radau_nodes(M - 1)
    raise ValueError(kind)
