"""Shared machinery for the T7 check scripts (docs/theory/T7-jacobian-preconditioning.md).

Conventions are those of T1 Section 8 (contract C1-C10) and of t1_common.py:
  * element unknowns u[c, k, j]  (component, tau-degree, xi-degree; xi fastest), Chebyshev coefficients;
  * residual (T1 (2.3), units of q):
        R_i = L_tau u - l^-(tau) u_prev(xi, +1)
              + nu [ Pi_N d_xi I_M f(u) + l^+(xi) Pi_N I_M D^-_{i+1/2} + l^-(xi) Pi_N I_M D^+_{i-1/2} ]
              - (dt/2) Pi_N I_M S(u),                       nu = dt / ds,
    nonlinear terms on the padded tensor CGL grid with M+1 nodes per direction (M = N: collocation);
  * fluctuations with a FROZEN dissipation matrix Theta (C10: non-smooth branches frozen in a linear solve):
        D^-/+ = 1/2 (f(q_R) - f(q_L)) -/+ 1/2 Theta (q_R - q_L),
    Theta = s I (Rusanov, s = max(|lambda|) over both traces) or Theta = |A(q_mean)| ("roe": upwind);
  * non-periodic pipe; ghost states at both ends are fixed data (their variation is zero).

Everything a preconditioner needs is derived from the exact per-tau-node spatial operators G(tau_k)
(blocks of size m(N+1)), from which the exact element blocks are
        B = I_m (x) L_tau (x) I  +  sum_k (Back[:,k] Eval[k,:]) (x) G(tau_k).
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from t1_common import cgl, dmat, lift, leg_proj_matrix, int_T, vander

GAMMA = 1.4


# ------------------------------------------------------------------------------------ operators
class Ops:
    """1D operators for trial degree N and padded nodal degree M >= N (N >= 1)."""

    def __init__(self, N, M=None):
        M = N if M is None else M
        self.N, self.M, self.n1, self.M1 = N, M, N + 1, M + 1
        self.D = dmat(N)
        self.lp, self.lm = lift(N, +1), lift(N, -1)
        self.one, self.alt = np.ones(N + 1), (-1.0) ** np.arange(N + 1)
        self.Lt = self.D + np.outer(self.lm, self.alt)            # L_tau = d/dtau + l^- ev_{-1}
        self.x = cgl(M)                                           # padded nodes, descending
        self.E = C.chebvander(self.x, N)                          # coefficients(N) -> values(M nodes)
        W = np.linalg.inv(vander(M))                              # values(M nodes) -> coefficients(M)
        P = leg_proj_matrix(M, N)                                 # Pi_N on P_M (Chebyshev coefficients)
        self.Bk = P @ W                                           # Pi_N I_M
        self.BkD = P @ dmat(M) @ W                                # Pi_N d/dxi I_M  (derivative BEFORE Pi_N, C5)
        self.wmean = 0.5 * int_T(M) @ W                           # mean over [-1,1] from nodal values
        self.Q = np.einsum("ak,kx->kax", self.Bk, self.E)         # Q_k = Back[:,k] Eval[k,:]; sum_k Q_k = I


# ------------------------------------------------------------------------------------ physics
class Advection:
    m, name = 1, "advection"

    def __init__(self, a=1.0):
        self.a = a

    def flux(self, q):
        return self.a * q

    def A(self, q):
        return np.full((1, 1) + q.shape[1:], self.a, dtype=q.dtype)

    def source(self, q, x):
        return np.zeros_like(q)

    def Sq(self, q, x):
        return np.zeros((1, 1) + q.shape[1:], dtype=q.dtype)

    def speed(self, q):
        return np.abs(self.a) + 0.0 * np.abs(q[0])


class Burgers(Advection):
    name = "burgers"

    def __init__(self):
        pass

    def flux(self, q):
        return 0.5 * q * q

    def A(self, q):
        return q[None].copy()

    def speed(self, q):
        return np.abs(q[0])


class Euler:
    """Quasi-1D Euler per unit area, q = (rho, rho u, rho E), ideal gas:
    q_t + f(q)_x = -a(x) g(q),  a = (ln A)',  g = f - (0, p, 0).
    Optional linear relaxation toward q_ref is not part of this class (see Relaxed2)."""
    m, name = 3, "euler"

    def __init__(self, dlnA=None, gamma=GAMMA):
        self.g = gamma
        self.dlnA = dlnA or (lambda x: 0.0 * x)

    def prim(self, q):
        rho, mom, E = q
        u = mom / rho
        p = (self.g - 1) * (E - 0.5 * mom * u)
        return rho, u, p

    def flux(self, q):
        rho, u, p = self.prim(q)
        return np.array([q[1], q[1] * u + p, u * (q[2] + p)])

    def A(self, q):
        g = self.g
        rho, u, p = self.prim(q)
        E = q[2]
        z, o = 0.0 * u, 1.0 + 0.0 * u
        return np.array([[z, o, z],
                         [0.5 * (g - 3) * u * u, (3 - g) * u, (g - 1) * o],
                         [-g * u * E / rho + (g - 1) * u ** 3, g * E / rho - 1.5 * (g - 1) * u * u, g * u]])

    def dp(self, q):
        rho, u, p = self.prim(q)
        return (self.g - 1) * np.array([0.5 * u * u, -u, 1.0 + 0.0 * u])

    def source(self, q, x):
        rho, u, p = self.prim(q)
        f = self.flux(q)
        f[1] = f[1] - p
        return -self.dlnA(x) * f

    def Sq(self, q, x):
        G = self.A(q)
        G[1] = G[1] - self.dp(q)
        return -self.dlnA(x) * G

    def speed(self, q):
        rho, u, p = self.prim(q)
        return np.abs(u) + np.sqrt(self.g * np.abs(p / rho))


class Relaxed2:
    """Two ideal-gas Euler 'phases' (q = (q^1, q^2), m = 6) coupled by linear velocity and temperature
    (energy) relaxation with rate kappa: a minimal model of the stiff interphase sources of D5.
        S = kappa * ( 0, m_2 w - m_1 (1-w), E-exchange ;  opposite )   (conserves total mass, momentum, energy)
    implemented as the constant-coefficient linear exchange S = -kappa * C q, C = c (x) [[1,-1],[-1,1]] on the
    momentum and energy rows. The flux Jacobian (block diagonal) and C do not commute."""
    m, name = 6, "relaxed two-fluid"

    def __init__(self, kappa):
        self.e = Euler()
        self.kappa = kappa
        Cm = np.zeros((6, 6))
        for r in (1, 2):
            Cm[r, r], Cm[r, r + 3], Cm[r + 3, r], Cm[r + 3, r + 3] = 1, -1, -1, 1
        self.Cm = Cm

    def flux(self, q):
        return np.concatenate([self.e.flux(q[:3]), self.e.flux(q[3:])])

    def A(self, q):
        A = np.zeros((6, 6) + q.shape[1:], dtype=q.dtype)
        A[:3, :3], A[3:, 3:] = self.e.A(q[:3]), self.e.A(q[3:])
        return A

    def source(self, q, x):
        return -self.kappa * np.einsum("cd,d...->c...", self.Cm, q)

    def Sq(self, q, x):
        return -self.kappa * (self.Cm.reshape((6, 6) + (1,) * (q.ndim - 1)) + np.zeros((6, 6) + q.shape[1:]))

    def speed(self, q):
        return np.maximum(self.e.speed(q[:3]), self.e.speed(q[3:]))


def absmat(A):
    """|A| = R |Lambda| R^-1 for the trailing-index stack A[c, d, ...] (real, diagonalizable)."""
    Am = np.moveaxis(A, (0, 1), (-2, -1))
    lam, R = np.linalg.eig(Am)
    out = (R * np.abs(lam)[..., None, :]) @ np.linalg.inv(R)
    return np.moveaxis(out.real, (-2, -1), (0, 1))


# ------------------------------------------------------------------------------------ slab
class Slab:
    """One space-time slab of a non-periodic pipe [0, 1] with K uniform elements, linearized (exactly) at the
    coefficient state U[i, c, k, j]."""

    def __init__(self, phys, N, K, dt, U, M=None, flux="rusanov", t0=0.0):
        self.ph, self.N, self.K, self.dt = phys, N, K, dt
        self.op = Ops(N, M)
        self.m, self.n1 = phys.m, N + 1
        self.ds = 1.0 / K
        self.nu = dt / self.ds
        self.b = self.m * self.n1 ** 2
        self.r = self.m * self.n1
        self.fluxname = flux
        self.xn = (np.arange(K)[:, None] + 0.5 * (1 + self.op.x[None, :])) * self.ds   # x at padded nodes
        self.set_state(U)

    # -- nodal data and frozen branches
    def nodal(self, U):
        E = self.op.E
        return np.einsum("ka,jb,icab->ickj", E, E, U)

    def traces(self, U):
        op = self.op
        qR = np.einsum("ka,b,icab->ick", op.E, op.one, U)      # trace at xi = +1 of element i
        qL = np.einsum("ka,b,icab->ick", op.E, op.alt, U)      # trace at xi = -1 of element i
        return qL, qR

    def set_state(self, U, keep_ghost=False):
        self.U = U
        tl, tr = self.traces(U)
        if not (keep_ghost and hasattr(self, "ghostL")):
            self.ghostL, self.ghostR = tl[0].copy(), tr[-1].copy()          # fixed boundary data
        left, right = self.face_states(U)
        ph = self.ph
        if self.fluxname == "rusanov":
            s = np.maximum(ph.speed(np.moveaxis(left, 1, 0)), ph.speed(np.moveaxis(right, 1, 0)))   # (K+1, M1)
            self.Theta = np.einsum("cd,fk->fcdk", np.eye(self.m), s)
        else:
            mean = 0.5 * (left + right)
            self.Theta = np.moveaxis(absmat(ph.A(np.moveaxis(mean, 1, 0))), 2, 0)
        self.Theta = np.ascontiguousarray(self.Theta.real)

    def face_states(self, U):
        """left/right states at the K+1 faces, arrays (K+1, m, M1)."""
        tl, tr = self.traces(U)
        left = np.concatenate([self.ghostL[None].astype(U.dtype), tr])
        right = np.concatenate([tl, self.ghostR[None].astype(U.dtype)])
        return left, right

    # -- nonlinear residual (dtype-generic: used with complex step)
    def residual(self, U, Uprev_trace=None):
        op, ph, nu = self.op, self.ph, self.nu
        V = self.nodal(U)                                                   # (K, m, M1, M1)
        f = np.moveaxis(ph.flux(np.moveaxis(V, 1, 0)), 0, 1)
        x = self.xn[:, None, :] + 0.0 * V[:, 0]
        S = np.moveaxis(ph.source(np.moveaxis(V, 1, 0), x), 0, 1)
        R = np.einsum("ax,icxb->icab", op.Lt, U)
        R = R + nu * np.einsum("ak,bj,ickj->icab", op.Bk, op.BkD, f)
        R = R - 0.5 * self.dt * np.einsum("ak,bj,ickj->icab", op.Bk, op.Bk, S)
        left, right = self.face_states(U)
        fl = np.moveaxis(ph.flux(np.moveaxis(left, 1, 0)), 0, 1)
        fr = np.moveaxis(ph.flux(np.moveaxis(right, 1, 0)), 0, 1)
        diss = np.einsum("fcdk,fdk->fck", self.Theta, right - left)
        Dm, Dp = 0.5 * (fr - fl) - 0.5 * diss, 0.5 * (fr - fl) + 0.5 * diss
        R = R + nu * np.einsum("b,ak,ick->icab", op.lp, op.Bk, Dm[1:])
        R = R + nu * np.einsum("b,ak,ick->icab", op.lm, op.Bk, Dp[:-1])
        if Uprev_trace is not None:
            R = R - np.einsum("a,icb->icab", op.lm, Uprev_trace)
        return R

    # -- exact spatial operators per tau node: Gd, Gl, Gu of shape (K, M1, r, r), rows/cols [c][j]
    def spatial_blocks(self):
        op, ph, nu, K, m, n1 = self.op, self.ph, self.nu, self.K, self.m, self.n1
        V = self.nodal(self.U)
        Vq = np.moveaxis(V, 1, 0)
        Aq = np.moveaxis(ph.A(Vq), 2, 0)                                    # (K, m, m, M1, M1)
        x = self.xn[:, None, :] + 0.0 * V[:, 0]
        Sq = np.moveaxis(ph.Sq(Vq, x), 2, 0)
        Gd = nu * np.einsum("bj,icdkj,jy->ikcbdy", op.BkD, Aq, op.E)
        Gd -= 0.5 * self.dt * np.einsum("bj,icdkj,jy->ikcbdy", op.Bk, Sq, op.E)
        left, right = self.face_states(self.U)
        AL = np.moveaxis(ph.A(np.moveaxis(left, 1, 0)), 2, 0)               # (K+1, m, m, M1)
        AR = np.moveaxis(ph.A(np.moveaxis(right, 1, 0)), 2, 0)
        Th = self.Theta
        dDm_dL, dDm_dR = -0.5 * (AL - Th), 0.5 * (AR - Th)
        dDp_dL, dDp_dR = -0.5 * (AL + Th), 0.5 * (AR + Th)
        self.dD = (dDm_dL, dDm_dR, dDp_dL, dDp_dR)
        Gd += nu * np.einsum("b,icdk,y->ikcbdy", op.lp, dDm_dL[1:], op.one)     # right face, own trace
        Gd += nu * np.einsum("b,icdk,y->ikcbdy", op.lm, dDp_dR[:-1], op.alt)    # left face, own trace
        Gu = nu * np.einsum("b,icdk,y->ikcbdy", op.lp, dDm_dR[1:], op.alt)      # neighbour i+1 (its xi=-1 trace)
        Gl = nu * np.einsum("b,icdk,y->ikcbdy", op.lm, dDp_dL[:-1], op.one)     # neighbour i-1 (its xi=+1 trace)
        Gu[-1] = 0.0
        Gl[0] = 0.0
        r = m * n1
        sh = (K, op.M1, r, r)
        return Gd.reshape(sh), Gl.reshape(sh), Gu.reshape(sh)

    def expand(self, G, with_time=False):
        """(K, M1, r, r) spatial blocks -> (K, b, b) element blocks in layout [c][k][j]."""
        op, K, m, n1 = self.op, self.K, self.m, self.n1
        G6 = G.reshape(K, op.M1, m, n1, m, n1)
        B = np.einsum("kax,ikcbdy->icabdxy", op.Q, G6)
        if with_time:
            B += np.einsum("cd,ax,by->cabdxy", np.eye(m), op.Lt, np.eye(n1))[None]
        return B.reshape(K, self.b, self.b)

    def jacobian(self):
        """Exact block-tridiagonal Jacobian: Bd, Bl (coupling to i-1), Bu (coupling to i+1)."""
        Gd, Gl, Gu = self.spatial_blocks()
        self.G = (Gd, Gl, Gu)
        self.Bd, self.Bl, self.Bu = self.expand(Gd, True), self.expand(Gl), self.expand(Gu)
        return self.Bd, self.Bl, self.Bu

    def matvec(self, v):
        v = v.reshape(self.K, self.b)
        y = np.einsum("ipq,iq->ip", self.Bd, v)
        y[1:] += np.einsum("ipq,iq->ip", self.Bl[1:], v[:-1])
        y[:-1] += np.einsum("ipq,iq->ip", self.Bu[:-1], v[1:])
        return y.reshape(-1)

    def dense(self):
        K, b = self.K, self.b
        J = np.zeros((K * b, K * b))
        for i in range(K):
            J[i*b:(i+1)*b, i*b:(i+1)*b] = self.Bd[i]
            if i > 0:
                J[i*b:(i+1)*b, (i-1)*b:i*b] = self.Bl[i]
            if i < K - 1:
                J[i*b:(i+1)*b, (i+1)*b:(i+2)*b] = self.Bu[i]
        return J

    # -- matrix-free exact tangent by sum factorization (independent of the assembled blocks)
    def tangent(self, dU):
        op, ph, nu = self.op, self.ph, self.nu
        V = self.nodal(self.U)
        Vq = np.moveaxis(V, 1, 0)
        Aq = np.moveaxis(ph.A(Vq), 2, 0)
        x = self.xn[:, None, :] + 0.0 * V[:, 0]
        Sq = np.moveaxis(ph.Sq(Vq, x), 2, 0)
        dV = self.nodal(dU)
        df = np.einsum("icdkj,idkj->ickj", Aq, dV)
        dS = np.einsum("icdkj,idkj->ickj", Sq, dV)
        R = np.einsum("ax,icxb->icab", op.Lt, dU)
        R += nu * np.einsum("ak,bj,ickj->icab", op.Bk, op.BkD, df)
        R -= 0.5 * self.dt * np.einsum("ak,bj,ickj->icab", op.Bk, op.Bk, dS)
        tl, tr = self.traces(dU)
        z = np.zeros_like(tl[:1])
        dl, dr = np.concatenate([z, tr]), np.concatenate([tl, z])
        dDm_dL, dDm_dR, dDp_dL, dDp_dR = self.dD
        dDm = np.einsum("fcdk,fdk->fck", dDm_dL, dl) + np.einsum("fcdk,fdk->fck", dDm_dR, dr)
        dDp = np.einsum("fcdk,fdk->fck", dDp_dL, dl) + np.einsum("fcdk,fdk->fck", dDp_dR, dr)
        R += nu * np.einsum("b,ak,ick->icab", op.lp, op.Bk, dDm[1:])
        R += nu * np.einsum("b,ak,ick->icab", op.lm, op.Bk, dDp[:-1])
        return R


def project_state(fun, phys, N, K, dt, t0=0.0):
    """Chebyshev coefficients U[i, c, k, j] of the tensor-CGL interpolant of fun(x, t) -> (m, ...)."""
    x = cgl(N)
    ds = 1.0 / K
    X = (np.arange(K)[:, None, None] + 0.5 * (1 + x[None, None, :])) * ds + 0.0 * x[None, :, None]
    T = t0 + 0.5 * dt * (1 + x[None, :, None]) + 0.0 * X
    vals = np.moveaxis(fun(X, T), 0, 1)                                    # (K, m, n1, n1)
    W = np.linalg.inv(vander(N))
    return np.einsum("ak,bj,ickj->icab", W, W, vals)


def euler_state(M, eps=0.1, speed=0.0, gamma=GAMMA):
    """Smooth non-uniform base flow at Mach number M (c = 1, rho = 1 reference), amplitude eps, pattern
    speed 'speed' (wavelengths per unit time)."""
    def fun(x, t):
        ph = 2 * np.pi * (x - speed * t)
        rho = 1 + eps * np.sin(ph)
        u = M * (1 + eps * np.cos(ph + 0.7))
        p = (1 + eps * M * np.sin(2 * ph + 0.3)) / gamma
        return np.array([rho, rho * u, p / (gamma - 1) + 0.5 * rho * u * u])
    return fun


# ------------------------------------------------------------------------------------ linear algebra
def gmres(Aop, rhs, Pinv=None, tol=1e-8, restart=30, max_restarts=5, return_x=False):
    """Right-preconditioned restarted GMRES(restart), as KINSOL SPGMR with maxl = restart and
    max_restarts restarts (stdg defaults 30 / 5). Returns (iterations, converged, relres)."""
    n = len(rhs)
    x = np.zeros(n)
    beta0 = np.linalg.norm(rhs)
    its = 0
    Pinv = Pinv or (lambda v: v)
    rel = 1.0
    for _ in range(max_restarts + 1):
        r = rhs - Aop(x) if its else rhs.copy()
        beta = np.linalg.norm(r)
        Q = np.zeros((restart + 1, n))
        H = np.zeros((restart + 1, restart))
        cs, sn, g = np.zeros(restart), np.zeros(restart), np.zeros(restart + 1)
        g[0] = beta
        Q[0] = r / beta
        kk = 0
        for k in range(restart):
            w = Aop(Pinv(Q[k]))
            for _ in range(2):
                h = Q[:k + 1] @ w
                w = w - h @ Q[:k + 1]
                H[:k + 1, k] += h
            hn = H[k + 1, k] = np.linalg.norm(w)
            for j in range(k):
                a, b_ = H[j, k], H[j + 1, k]
                H[j, k], H[j + 1, k] = cs[j] * a + sn[j] * b_, -sn[j] * a + cs[j] * b_
            rr = np.hypot(H[k, k], H[k + 1, k])
            cs[k], sn[k] = H[k, k] / rr, H[k + 1, k] / rr
            H[k, k], H[k + 1, k] = rr, 0.0
            g[k + 1] = -sn[k] * g[k]
            g[k] = cs[k] * g[k]
            its += 1
            kk = k + 1
            rel = abs(g[k + 1]) / beta0
            if rel < tol or hn == 0.0:
                break
            Q[k + 1] = w / hn
        y = np.linalg.solve(np.triu(H[:kk, :kk]), g[:kk])
        x = x + Pinv(y @ Q[:kk])
        if rel < tol:
            break
    return (its, rel < tol, rel, x) if return_x else (its, rel < tol, rel)


def thomas_factor(Bd, Bl, Bu):
    """Block-Thomas factorization (no pivoting across blocks); returns the inverses of the Schur blocks."""
    K = Bd.shape[0]
    Si = np.empty_like(Bd)
    Si[0] = np.linalg.inv(Bd[0])
    for i in range(1, K):
        Si[i] = np.linalg.inv(Bd[i] - Bl[i] @ Si[i - 1] @ Bu[i - 1])
    return Si


def thomas_solve(Si, Bl, Bu, f):
    K = Si.shape[0]
    y = np.empty_like(f, dtype=np.result_type(Si, f))
    y[0] = f[0]
    for i in range(1, K):
        y[i] = f[i] - Bl[i] @ (Si[i - 1] @ y[i - 1])
    x = np.empty_like(y)
    x[-1] = Si[-1] @ y[-1]
    for i in range(K - 2, -1, -1):
        x[i] = Si[i] @ (y[i] - Bu[i] @ x[i + 1])
    return x


# ------------------------------------------------------------------------------------ preconditioners
def prec_block_jacobi(sl, blocks=None):
    inv = np.linalg.inv(sl.Bd if blocks is None else blocks)
    return lambda v: np.einsum("ipq,iq->ip", inv, v.reshape(sl.K, sl.b)).reshape(-1)


def prec_line(sl):
    Si = thomas_factor(sl.Bd, sl.Bl, sl.Bu)
    return lambda v: thomas_solve(Si, sl.Bl, sl.Bu, v.reshape(sl.K, sl.b)).reshape(-1)


def tau_mean(sl, G):
    """tau-frozen spatial operator: mean over the slab of G(tau_k) (exact mean of the interpolant)."""
    return np.einsum("k,ikpq->ipq", sl.op.wmean, G)


def td_element_blocks(sl):
    """'TD' element approximation: L_tau (x) I + I (x) Gbar_d  (coefficients frozen in tau only)."""
    Gb = tau_mean(sl, sl.G[0]).reshape(sl.K, sl.m, sl.n1, sl.m, sl.n1)
    I = np.eye(sl.n1)
    B = np.einsum("ax,icbdy->icabdxy", I, Gb)
    B += np.einsum("cd,ax,by->cabdxy", np.eye(sl.m), sl.op.Lt, I)[None]
    return B.reshape(sl.K, sl.b, sl.b)


def kfd_element_blocks(sl, return_parts=False):
    """'KFD' element approximation: flux Jacobian frozen at the element mean state, characteristic
    decomposition Abar = R Lambda R^-1, per field the Kronecker sum L_tau (x) I + nu I (x) G_f with
        G_f = lambda_f D + 1/2 (theta_R - lambda_f) l^+ e_+^T + 1/2 (theta_L + lambda_f) l^- e_-^T.
    Rusanov: theta = slab/face mean of s; 'roe': theta = |lambda_f|. Sources are dropped."""
    op, ph, K, m, n1 = sl.op, sl.ph, sl.K, sl.m, sl.n1
    qbar = np.einsum("k,j,ickj->ci", op.wmean, op.wmean, sl.nodal(sl.U))       # element means (m, K)
    Abar = np.moveaxis(ph.A(qbar), 2, 0)                                       # (K, m, m)
    B = np.zeros((K, sl.b, sl.b))
    parts = []
    Lp, Lm = np.outer(op.lp, op.one), np.outer(op.lm, op.alt)
    I = np.eye(n1)
    for i in range(K):
        lam, R = np.linalg.eig(Abar[i])
        lam, R = lam.real, R.real
        Ri = np.linalg.inv(R)
        if sl.fluxname == "rusanov":
            thL = np.full(m, sl.op.wmean @ sl.Theta[i, 0, 0])
            thR = np.full(m, sl.op.wmean @ sl.Theta[i + 1, 0, 0])
        else:
            thL = thR = np.abs(lam)
        Gf = [lam[f] * op.D + 0.5 * (thR[f] - lam[f]) * Lp + 0.5 * (thL[f] + lam[f]) * Lm for f in range(m)]
        for f in range(m):
            B[i] += np.kron(np.outer(R[:, f], Ri[f]), np.kron(op.Lt, I) + sl.nu * np.kron(I, Gf[f]))
        parts.append((R, Ri, Gf))
    return (B, parts) if return_parts else B


def kfd_apply(sl, parts, v):
    """Fast-diagonalization application of the KFD inverse: per element and field solve the Sylvester
    equation L_tau X + nu X G_f^T = F through eigendecompositions (O(m (N+1)^3) per element)."""
    op, K, m, n1 = sl.op, sl.K, sl.m, sl.n1
    th, S = np.linalg.eig(op.Lt)
    Sinv = np.linalg.inv(S)
    F = v.reshape(K, m, n1, n1)
    out = np.empty_like(F)
    for i in range(K):
        R, Ri, Gf = parts[i]
        W = np.einsum("fc,ckj->fkj", Ri, F[i])
        for f in range(m):
            mu, Z = np.linalg.eig(sl.nu * Gf[f])
            Y = Sinv @ W[f] @ np.linalg.inv(Z).T
            Y = Y / (th[:, None] + mu[None, :])
            W[f] = (S @ Y @ Z.T).real
        out[i] = np.einsum("cf,fkj->ckj", R, W)
    return out.reshape(-1)


class TDLine:
    """Stage-diagonalized line solve: the slab Jacobian with coefficients frozen in tau is
    L_tau (x) I + I (x) Gbar (Gbar block tridiagonal, blocks r = m(N+1)); with L_tau = S diag(theta) S^-1
    it decouples into N+1 complex block-tridiagonal systems theta_k I + Gbar with blocks of size r."""

    def __init__(self, sl):
        self.sl = sl
        op = sl.op
        self.th, self.S = np.linalg.eig(op.Lt)
        self.Sinv = np.linalg.inv(self.S)
        Gd, Gl, Gu = (tau_mean(sl, G) for G in sl.G)
        self.Gl, self.Gu = Gl.astype(complex), Gu.astype(complex)
        I = np.eye(sl.r)
        self.Si = [thomas_factor(Gd + th * I[None], self.Gl, self.Gu) for th in self.th]

    def __call__(self, v):
        sl = self.sl
        F = v.reshape(sl.K, sl.m, sl.n1, sl.n1)
        Fh = np.einsum("ak,ickj->iacj", self.Sinv, F).reshape(sl.K, sl.n1, sl.r)
        X = np.empty_like(Fh)
        for k in range(sl.n1):
            X[:, k] = thomas_solve(self.Si[k], self.Gl, self.Gu, Fh[:, k])
        X = X.reshape(sl.K, sl.n1, sl.m, sl.n1)
        return np.einsum("ka,iacj->ickj", self.S, X).real.reshape(-1)


class PMG:
    """Two-level p-multigrid preconditioner. Prolongation: zero padding of Chebyshev coefficients
    (exact embedding P_Nc in P_N); restriction: L2 projection Pi_Nc (Galerkin) or Chebyshev truncation;
    coarse operator R J P (block tridiagonal) solved exactly by block-Thomas; smoother: any element-block
    inverse. cycle 'V01': coarse correction then one post-smoothing (1 extra J v); 'V11': pre + post (2)."""

    def __init__(self, sl, Nc, smoother, coarsen_time=True, restriction="galerkin", cycle="V01"):
        self.sl, self.sm, self.cycle = sl, smoother, cycle
        N, n1, m = sl.N, sl.n1, sl.m
        P1 = np.eye(n1)[:, :Nc + 1]
        R1 = leg_proj_matrix(N, Nc) if restriction == "galerkin" else P1.T
        Pt, Rt = (P1, R1) if coarsen_time else (np.eye(n1), np.eye(n1))
        self.P = np.kron(np.eye(m), np.kron(Pt, P1))
        self.R = np.kron(np.eye(m), np.kron(Rt, R1))
        self.bc = self.P.shape[1]
        self.Cd, self.Cl, self.Cu = (self.R @ B @ self.P for B in (sl.Bd, sl.Bl, sl.Bu))
        self.Si = thomas_factor(self.Cd, self.Cl, self.Cu)

    def coarse(self, r):
        rc = r.reshape(self.sl.K, self.sl.b) @ self.R.T
        xc = thomas_solve(self.Si, self.Cl, self.Cu, rc)
        return (xc @ self.P.T).reshape(-1)

    def __call__(self, r):
        sl = self.sl
        if self.cycle == "V11":
            x = self.sm(r)
            x = x + self.coarse(r - sl.matvec(x))
        else:
            x = self.coarse(r)
        return x + self.sm(r - sl.matvec(x))


def make_slab(kind, N, K, cfl, mach=None, flux="rusanov", M=None, eps=0.1, dlnA=True, phi=0.05):
    """Standard test slabs. cfl is the largest wave CFL: dt = cfl * ds / max|lambda| (acoustic for Euler).
    phi: number of wavelengths the base state travels within the slab (unsteadiness of the linearization
    point; phi = 0 gives coefficients constant in tau)."""
    ds = 1.0 / K
    if kind == "advection":
        ph, lmax = Advection(1.0), 1.0
    elif kind == "burgers":
        ph, lmax = Burgers(), 1.0 + 5 * eps
    else:
        ph = Euler(dlnA=(lambda x: 0.5 * np.cos(2 * np.pi * x)) if dlnA else None)
        lmax = mach * (1 + eps) + 1.05
    dt = cfl * ds / lmax
    sp = phi / dt
    if kind == "advection":
        fun = lambda x, t: np.array([np.sin(2 * np.pi * (x - sp * t))])
    elif kind == "burgers":
        fun = lambda x, t: np.array([1.0 + 5 * eps * np.sin(2 * np.pi * (x - sp * t))])
    else:
        fun = euler_state(mach, eps, sp)
    U = project_state(fun, ph, N, K, dt)
    sl = Slab(ph, N, K, dt, U, M=M, flux=flux)
    sl.jacobian()
    return sl


PRECS = ("BJ", "KFD", "TDJ", "pMGx0", "pMG1", "TDL", "LINE")


def build_prec(sl, name):
    """Preconditioners of the study (Section 6 of the chapter)."""
    if name == "BJ":
        return prec_block_jacobi(sl)
    if name == "KFD":
        return prec_block_jacobi(sl, kfd_element_blocks(sl))
    if name == "TDJ":
        return prec_block_jacobi(sl, td_element_blocks(sl))
    if name == "pMGx0":                       # xi-only coarsening to N_c = 0, full degree in tau
        return PMG(sl, 0, prec_block_jacobi(sl), coarsen_time=False)
    if name == "pMG1":                        # coarsening to N_c = 1 in xi and tau
        return PMG(sl, min(1, sl.N), prec_block_jacobi(sl), coarsen_time=True)
    if name == "TDL":
        return TDLine(sl)
    if name == "LINE":
        return prec_line(sl)
    if name == "AUTO":
        return AutoLine(sl)
    raise ValueError(name)


UROUND = np.finfo(float).eps
FNORMTOL = UROUND ** (1.0 / 3.0)          # KINSOL default fnormtol (PLAN.md D16)


def kinsol_linear_status(Aop, F0, Pinv, restart=30, max_restarts=5, mxiter=200, budget=None):
    """Emulation of KINSOL's default inexact Newton iteration on the LINEAR problem F(x) = F0 + J x = 0
    (kinsol.c of the pinned SUNDIALS: KINForcingTerm, KINStop, KINLinSolDrv), no tuned parameter:
      * forcing term: Eisenstat-Walker choice 1 (KINSOL default), eta_0 = 0.5,
            eta <- | ||F_new|| - ||F + J p|| | / ||F||   (= 0 for a linear problem),
            safeguard eta_safe = eta_old^((1+sqrt 5)/2) if >= 0.1, then eta in [1e-4, 0.9];
      * linear stopping test ||F + J p||_2 <= eps, eps = max(0.01 fnormtol, (eta + uround) ||F||_2);
      * nonlinear stopping test ||F||_inf <= fnormtol = uround^(1/3); at most mxiter = 200 Newton steps;
      * right-preconditioned SPGMR with the stdg defaults maxl = 30 and 5 restarts. kinLsSolve accepts
        SUNLS_RES_REDUCED (the linear residual decreased but the test was not met) at every Newton step, so
        the step is then taken and no flag is raised. If SPGMR cannot reduce the residual at all
        (SUNLS_CONV_FAIL), KINSOL rebuilds the preconditioner once; the preconditioner of a linear problem
        is the same after the rebuild, so KINSOL returns KIN_LINSOLV_NO_RECOVERY.
    F0 is scaled to ||F0||_inf = 1 (fscale = 1).
    Returns (total Krylov iterations, Newton steps, status, Krylov iterations per Newton step) with status
      'ok'      converged (KIN_SUCCESS);
      'NR'      KIN_LINSOLV_NO_RECOVERY (SPGMR made no progress at all);
      'MXIT'    KIN_MAXITER_REACHED (mxiter = 200);
      'cap'     the reporting cap 'budget' of this study was exceeded (not a KINSOL return; the run was
                still progressing, each linear solve RES_REDUCED)."""
    F = F0 / np.abs(F0).max()
    eta, alpha = 0.5, 0.5 * (1 + np.sqrt(5.0))
    total, per = 0, []
    for newton in range(1, mxiter + 1):
        fn = np.linalg.norm(F)
        eps = max(0.01 * FNORMTOL, (eta + UROUND) * fn)
        its, _, _, p = gmres(Aop, -F, Pinv, tol=eps / fn, restart=restart, max_restarts=max_restarts,
                             return_x=True)
        total += its
        per.append(its)
        Fn = F + Aop(p)
        if not np.linalg.norm(Fn) < fn:                      # SUNLS_CONV_FAIL twice -> NO_RECOVERY
            return total, newton, "NR", per
        F = Fn
        if np.abs(F).max() <= FNORMTOL:
            return total, newton, "ok", per
        if budget and total > budget:                        # reporting cap of the study, not a solver gate
            return total, newton, "cap", per
        safe = eta ** alpha
        eta = min(max(0.0, safe if safe >= 0.1 else 0.0, 1e-4), 0.9)
    return total, mxiter, "MXIT", per


def kinsol_linear(Aop, F0, Pinv, restart=30, max_restarts=5, mxiter=200, budget=None):
    """kinsol_linear_status reduced to (total Krylov iterations, Newton steps, converged)."""
    total, newton, status, _ = kinsol_linear_status(Aop, F0, Pinv, restart, max_restarts, mxiter, budget)
    return total, newton, status == "ok"


# ------------------------------------------------------------------------------------ TDL admissibility
def char_speeds(sl):
    """Characteristic speeds at the nodes where the Jacobian is evaluated: array (K, m, M1, M1) =
    (element, field, tau-node, xi-node) on the padded tensor CGL grid of the current state U.
    Euler: (u - c, u, u + c); scalar laws: dflux/dq."""
    V = np.moveaxis(sl.nodal(sl.U), 1, 0)                                # (m, K, M1, M1)
    if isinstance(sl.ph, Euler):
        rho, u, p = sl.ph.prim(V)
        c = np.sqrt(sl.ph.g * p / rho)
        lam = np.array([u - c, u, u + c])
    else:
        lam = np.linalg.eigvals(np.moveaxis(sl.ph.A(V), (0, 1), (-2, -1))).real
        lam = np.moveaxis(lam, -1, 0)
    return np.moveaxis(lam, 0, 1)


def tdl_element_ok(sl):
    """Exact, threshold-free TDL predicate per element (lead ruling on review item B1): True iff no
    characteristic speed changes sign across the element's tau-nodes, at any of its spatial nodes, i.e.
    for every field f and xi-node j the values lambda_f(tau_k, xi_j) are not both > 0 and < 0 for some k.
    A speed that is exactly zero at some tau-nodes and of one sign at the others is not a sign change."""
    lam = char_speeds(sl)                                                # (K, m, tau, xi)
    change = (lam.max(axis=2) > 0) & (lam.min(axis=2) < 0)               # (K, m, xi)
    return ~change.any(axis=(1, 2))


class AutoLine:
    """Predicate-selected slab preconditioner: TDL for the pipe line if every element passes
    tdl_element_ok, otherwise the exact line solve (LINE). The stage decoupling of Prop 4.5 is a property
    of the whole line operator, so one failing element sends the line to LINE (Section 9.1)."""

    def __init__(self, sl):
        self.ok = tdl_element_ok(sl)
        self.level = "TDL" if self.ok.all() else "LINE"
        self.P = TDLine(sl) if self.level == "TDL" else prec_line(sl)

    def __call__(self, v):
        return self.P(v)


def study(sl, names=PRECS, seed=3, **kw):
    """Total Krylov iterations of the KINSOL-default emulation; {name: krylov or None (not converged)}."""
    rhs = np.random.default_rng(seed).standard_normal(sl.K * sl.b)
    out = {}
    for nm in names:
        P = build_prec(sl, nm)
        its, nwt, status, per = kinsol_linear_status(sl.matvec, rhs, P, **kw)
        out[nm] = its if status == "ok" else None
        out[nm + "/status"] = status
        out[nm + "/newton"] = nwt
        out[nm + "/per_newton"] = per
        if nm == "AUTO":
            out["AUTO/level"] = P.level
            out["AUTO/failing_elements"] = int((~P.ok).sum())
    return out


def fmt(v, status=None):
    """Total Krylov iterations, or the KINSOL return of a failed run (see kinsol_linear_status):
    'NR' = KIN_LINSOLV_NO_RECOVERY, 'MXIT' = KIN_MAXITER_REACHED, 'cap' = reporting cap of the study."""
    if v is None:
        return f"{status or '-':>5}"
    return f"{v:5d}"


def cell(r, nm):
    """fmt of study() result r for preconditioner nm, with the KINSOL return for a failed run."""
    return fmt(r[nm], r.get(nm + "/status"))
