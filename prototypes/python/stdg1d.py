"""Implicit space-time Chebyshev DG for 1D scalar conservation laws (periodic).

Reference prototype for PLAN.md D2/D3 (work package P0).  Not part of the C++ build.

Discretisation (per space-time element, one time element per slab)
-----------------------------------------------------------------
    x = x_i + (dx/2) xi,   t = t^n + (dt/2)(1 + tau),   xi, tau in [-1, 1].

Trial space  q(xi,tau) = sum_{a,b<=N} q_ab T_a(xi) T_b(tau)  (tensor Chebyshev).
Unknowns are stored as nodal values at the tensor CGL grid
    xi_k = cos(pi k/N),  tau_j = cos(pi j/N),  k,j = 0..N
(index 0 <-> +1, index N <-> -1), array layout Q[e, j(tau), k(xi)].  Nodal and
modal (Chebyshev coefficient) representations are related by a DCT-I.

Strong form with Legendre-test lifting (all terms are polynomials in P_N x P_N,
so "residual == 0 in P_N x P_N" is equivalent to testing with all Legendre
P_a(xi) P_b(tau), a,b<=N, and may be imposed at the CGL nodes):

    d_tau q + l-_tau (q(.,-1) - qprev(.,+1))
      + (dt/dx) [ d_xi I_N f(q) + l+_xi D-_{i+1/2}(tau) + l-_xi D+_{i-1/2}(tau) ] = 0

where l+-(.) = sum_{j<=N} (2j+1)/2 (+-1)^j P_j(.) (Chebyshev coefficients obtained by
Legendre->Chebyshev conversion) satisfies  int v l+- = v(+-1) for v in P_N,
I_N is CGL interpolation (collocation + DCT), and
    D- = G(qL,qR) - f(qL),   D+ = f(qR) - G(qL,qR),   G = Rusanov.
(dt/2)*(2/dx) = dt/dx.  Face fluctuations are functions of tau, collocated at the
tau CGL nodes.

Slab system R(Q; Qprev) = 0 is solved by Newton with
  * dense LU of the exact Jacobian (complex-step, graph-coloured), or
  * GMRES (scipy) with matrix-free exact J v (complex step), optionally left
    preconditioned by element-block Jacobi (inverse of the diagonal
    (N+1)^2 x (N+1)^2 element blocks of J).
"""
from __future__ import annotations

import math
import os

# small dense systems: multithreaded BLAS is far slower than one thread
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from dataclasses import dataclass, field

import numpy as np
import scipy.fft as sfft
import scipy.sparse.linalg as spla
from numpy.polynomial import chebyshev as Cheb
from numpy.polynomial import legendre as Leg
from scipy.linalg import lu_factor, lu_solve


# --------------------------------------------------------------------------
# Chebyshev / DCT toolbox
# --------------------------------------------------------------------------
class ChebOps:
    """1D Chebyshev-Gauss-Lobatto operations for polynomial degree N >= 1."""

    def __init__(self, N: int):
        assert N >= 1
        self.N = N
        self.nodes = np.cos(np.pi * np.arange(N + 1) / N)
        # Legendre-test lifting operators as nodal vectors
        self.lift_plus = self._lifting(+1.0)
        self.lift_minus = self._lifting(-1.0)
        # Clenshaw-Curtis weights (exact for degree <= N)
        c = np.zeros((N + 1, N + 1))
        for m in range(N + 1):
            e = np.zeros(N + 1)
            e[m] = 1.0
            c[m] = self.to_nodal(e)  # T_m at the nodes
        integ = np.array([0.0 if m % 2 else 2.0 / (1.0 - m * m) for m in range(N + 1)])
        # w solves  sum_k w_k T_m(x_k) = int T_m
        self.weights = np.linalg.solve(c, integ)

    # -- DCT-I based transforms along an axis (work for complex arrays) -----
    def to_modal(self, f, axis=-1):
        N = self.N
        y = sfft.dct(f, type=1, axis=axis) / N
        y = np.moveaxis(y, axis, 0).copy()
        y[0] *= 0.5
        y[N] *= 0.5
        return np.moveaxis(y, 0, axis)

    def to_nodal(self, c, axis=-1):
        N = self.N
        ch = np.moveaxis(np.asarray(c), axis, 0).astype(np.result_type(c, float)).copy()
        ch[0] *= 2.0
        ch[N] *= 2.0
        return sfft.dct(np.moveaxis(ch, 0, axis), type=1, axis=axis) * 0.5

    def diff(self, f, axis=-1):
        """Spectral derivative of the degree-N interpolant: nodal -> nodal."""
        c = self.to_modal(f, axis)
        dc = Cheb.chebder(c, axis=axis)  # length N along axis
        pad = [(0, 0)] * dc.ndim
        pad[axis if axis >= 0 else dc.ndim + axis] = (0, 1)
        return self.to_nodal(np.pad(dc, pad), axis)

    def _lifting(self, s):
        g = np.array([(2 * j + 1) / 2.0 * s**j for j in range(self.N + 1)])
        cheb_coef = Leg.Legendre(g).convert(kind=Cheb.Chebyshev).coef
        cc = np.zeros(self.N + 1)
        cc[: len(cheb_coef)] = cheb_coef
        return self.to_nodal(cc)

    def pad_matrices(self, M):
        """Over-integration ('padding') operators for M Gauss-Legendre points.

        E (M x N+1): nodal CGL values -> values at the Gauss points.
        P (N+1 x M): Gauss-point values -> nodal CGL values of the L2 (Legendre) projection onto P_N.
        """
        xg, wg = Leg.leggauss(M)
        E = np.stack([self.eval_at(e, xg) for e in np.eye(self.N + 1)], axis=1)
        a = np.arange(self.N + 1)
        Pg = np.stack([Leg.legval(xg, np.eye(self.N + 1)[j]) for j in a])  # P_j(xg)  (N+1, M)
        Pn = np.stack([Leg.legval(self.nodes, np.eye(self.N + 1)[j]) for j in a])  # P_j(nodes)
        P = Pn.T @ (((2 * a + 1) / 2.0)[:, None] * Pg * wg[None, :])
        return E, P

    def eval_at(self, f_nodal, xs):
        """Evaluate the interpolant (last axis) at points xs."""
        return Cheb.chebval(xs, self.to_modal(f_nodal).T)


# --------------------------------------------------------------------------
# Flux functions (complex-step safe)
# --------------------------------------------------------------------------
def _mat(A, X, axis):
    """Apply matrix A along `axis` of X."""
    return np.moveaxis(np.tensordot(A, X, axes=(1, axis)), 0, axis)


def _cabs(z):
    """|z| that is analytic for complex-step differentiation."""
    return np.where(np.real(z) >= 0, z, -z)


@dataclass
class Advection:
    a: float = 1.0
    linear: bool = True
    name: str = "advection"

    def f(self, q):
        return self.a * q

    def df(self, q):
        return self.a * np.ones_like(q)

    def speed(self, q):
        return np.full_like(q, abs(self.a))

    def exact(self, x, t, u0):
        return u0(x - self.a * t)


@dataclass
class Burgers:
    linear: bool = False
    name: str = "burgers"

    def f(self, q):
        return 0.5 * q * q

    def df(self, q):
        return q

    def speed(self, q):
        return _cabs(q)

    def exact(self, x, t, u0):
        """Characteristics x = x0 + u0(x0) t (valid before shock), Newton solve."""
        x0 = x - u0(x) * t
        for _ in range(60):
            g = x0 + u0(x0) * t - x
            h = 1e-7
            gp = (u0(x0 + h) - u0(x0 - h)) / (2 * h) * t + 1.0
            dx0 = g / gp
            x0 = x0 - dx0
            if np.max(np.abs(dx0)) < 1e-15:
                break
        return u0(x0)


def rusanov(flux, qL, qR):
    aL, aR = flux.speed(qL), flux.speed(qR)
    a = np.where(np.real(aL) >= np.real(aR), aL, aR)
    return 0.5 * (flux.f(qL) + flux.f(qR)) - 0.5 * a * (qR - qL)


# --------------------------------------------------------------------------
# Slab discretisation
# --------------------------------------------------------------------------
class SpaceTimeDG:
    """Space-time Chebyshev DG on a periodic mesh of `Ne` elements, one slab per step."""

    def __init__(self, N: int, Ne: int, flux, length: float = 1.0, pad: int | None = None,
                 pad_mode: str = "galerkin"):
        """pad=None: nonlinear terms by CGL collocation (the stated scheme).
        pad=M: nonlinear terms (volume flux and face fluctuations) evaluated at M Gauss points
        per direction and L2-projected back onto P_N (over-integration / dealiasing).
        pad_mode='galerkin' (default, T1 Prop 2.3 order of operations): d_xi f(q) = f'(q) q_xi is formed
        pointwise from the exact polynomial q, Pi_N is applied last, fluctuations use exact flux traces
        -> exactly the Galerkin form for polynomial f when M >= (3N+1)/2 (Burgers).
        pad_mode='project_first': f is projected to f_h in P_N first, then differentiated, and the
        fluctuations use the traces of f_h (conservative, but not the Galerkin form)."""
        assert Ne >= 3
        self.N, self.Ne, self.flux, self.pad, self.pad_mode = N, Ne, flux, pad, pad_mode
        self.dx = length / Ne
        self.ops = ChebOps(N)
        self.xi = self.ops.nodes
        self.m_loc = (N + 1) ** 2
        self.ndof = Ne * self.m_loc
        self.xc = (np.arange(Ne) + 0.5) * self.dx  # element centres
        self.x_nodes = self.xc[:, None] + 0.5 * self.dx * self.xi[None, :]
        # graph colouring: elements e, e' with e = e' (mod ncol) have disjoint stencils
        if pad:
            self.E, self.P = self.ops.pad_matrices(pad)
        self.ncol = next(c for c in range(3, Ne + 1) if Ne % c == 0)

    # Q has shape (..., Ne, N+1[tau], N+1[xi]) (leading batch axes allowed);
    # Qprev has shape (Ne, N+1[xi]) (trace at tau=+1 of the previous slab)
    def residual(self, Q, Qprev, dt):
        o, N = self.ops, self.N
        fl = self.flux
        R = o.diff(Q, axis=-2)  # d_tau q
        jump = Q[..., N, :] - Qprev  # q(.,-1) - qprev(.,+1)
        R = R + o.lift_minus[:, None] * jump[..., None, :]
        qL = Q[..., :, 0]  # xi=+1 trace of element e (left state of face e+1/2)
        qR = np.roll(Q, -1, axis=-3)[..., :, N]  # xi=-1 trace of element e+1
        if self.pad and self.pad_mode == "galerkin":
            Qg = _mat(self.E, _mat(self.E, Q, -2), -1)
            Qxg = _mat(self.E, _mat(self.E, o.diff(Q, axis=-1), -2), -1)  # exact q_xi at the Gauss points
            dxF = _mat(self.P, _mat(self.P, fl.df(Qg) * Qxg, -2), -1)  # Pi_N applied last
            qLg, qRg = _mat(self.E, qL, -1), _mat(self.E, qR, -1)
            G = rusanov(fl, qLg, qRg)
            Dm = _mat(self.P, G - fl.f(qLg), -1)  # Pi^tau_N D-_{e+1/2}
            Dp = _mat(self.P, fl.f(qRg) - G, -1)
        elif self.pad:
            Qg = _mat(self.E, _mat(self.E, Q, -2), -1)  # M x M points
            Fh = _mat(self.P, _mat(self.P, fl.f(Qg), -2), -1)  # projected flux f_h in P_N x P_N
            dxF = o.diff(Fh, axis=-1)
            qLg, qRg = _mat(self.E, qL, -1), _mat(self.E, qR, -1)
            Gh = _mat(self.P, rusanov(fl, qLg, qRg), -1)  # projected numerical flux G_h(tau)
            # fluctuations use the *same* polynomial flux f_h as the volume term (keeps conservation)
            Dm = Gh - Fh[..., :, 0]
            Dp = np.roll(Fh, -1, axis=-3)[..., :, N] - Gh
        else:
            dxF = o.diff(fl.f(Q), axis=-1)
            G = rusanov(fl, qL, qR)
            Dm = G - fl.f(qL)  # D-_{e+1/2}
            Dp = fl.f(qR) - G  # D+_{e+1/2}
        Dp_left = np.roll(Dp, 1, axis=-2)  # D+_{e-1/2} seen by element e  (axes: ..., Ne, Nt)
        R = R + (dt / self.dx) * (
            dxF + o.lift_plus * Dm[..., None] + o.lift_minus * Dp_left[..., None]
        )
        return R

    def _res_flat(self, qf, Qprev, dt):
        """Residual of flat unknown vector(s) of shape (..., ndof)."""
        sh = qf.shape[:-1]
        Q = qf.reshape(sh + (self.Ne, self.N + 1, self.N + 1))
        return self.residual(Q, Qprev, dt).reshape(sh + (self.ndof,))

    # -- exact Jacobian by complex step ------------------------------------
    def jvp(self, qf, Qprev, dt, v, h=1e-30):
        return np.imag(self._res_flat(qf + 1j * h * v, Qprev, dt)) / h

    def _colored_responses(self, qf, Qprev, dt, h=1e-30):
        """Yield (colour, local dof, response (Ne, m_loc)); all local dofs of a colour in one batch."""
        Ne, m = self.Ne, self.m_loc
        for c in range(self.ncol):
            V = np.zeros((m, Ne, m))
            V[np.arange(m)[:, None], np.arange(c, Ne, self.ncol)[None, :], np.arange(m)[:, None]] = 1.0
            resp = np.imag(self._res_flat(qf + 1j * h * V.reshape(m, -1), Qprev, dt)).reshape(m, Ne, m) / h
            for loc in range(m):
                yield c, loc, resp[loc]

    def jacobian_dense(self, qf, Qprev, dt):
        Ne, m = self.Ne, self.m_loc
        J = np.zeros((self.ndof, self.ndof))
        for c, loc, resp in self._colored_responses(qf, Qprev, dt):
            for e in range(c, Ne, self.ncol):
                col = e * m + loc
                for de in (-1, 0, 1):
                    r = (e + de) % Ne
                    J[r * m : (r + 1) * m, col] = resp[r]
        return J

    def jacobian_sparse(self, qf, Qprev, dt):
        """Same exact Jacobian as jacobian_dense, assembled as a sparse (CSC) matrix."""
        import scipy.sparse as sp
        Ne, m = self.Ne, self.m_loc
        rows, cols, vals = [], [], []
        ar = np.arange(m)
        for c, loc, resp in self._colored_responses(qf, Qprev, dt):
            for e in range(c, Ne, self.ncol):
                for de in (-1, 0, 1):
                    r = (e + de) % Ne
                    rows.append(r * m + ar)
                    cols.append(np.full(m, e * m + loc))
                    vals.append(resp[r])
        return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.ndof,) * 2)

    def jacobian_blocks(self, qf, Qprev, dt):
        Ne, m = self.Ne, self.m_loc
        B = np.zeros((Ne, m, m))
        for c, loc, resp in self._colored_responses(qf, Qprev, dt):
            for e in range(c, Ne, self.ncol):
                B[e, :, loc] = resp[e]
        return B

    # -- initial data and diagnostics ---------------------------------------
    def initial_trace(self, u0):
        return u0(self.x_nodes)

    def mass(self, trace):
        """int q dx from the tau=+1 trace (Clenshaw-Curtis exact for degree N)."""
        return 0.5 * self.dx * np.sum(trace * self.ops.weights[None, :])

    def energy(self, trace):
        """int q^2/2 dx using exact quadrature of the degree-N polynomial squared (padded)."""
        n = 2 * self.N + 1
        xg, wg = np.polynomial.legendre.leggauss(n)
        vals = self.ops.eval_at(trace, xg)
        return 0.5 * self.dx * 0.5 * np.sum(vals**2 * wg[None, :])

    def l2_error(self, trace, exact_fn, ng=None):
        ng = ng or self.N + 8
        xg, wg = np.polynomial.legendre.leggauss(ng)
        vals = self.ops.eval_at(trace, xg)
        xs = self.xc[:, None] + 0.5 * self.dx * xg[None, :]
        err = vals - exact_fn(xs)
        return math.sqrt(0.5 * self.dx * np.sum(err**2 * wg[None, :]))


# --------------------------------------------------------------------------
# Slab solver
# --------------------------------------------------------------------------
@dataclass
class SolveStats:
    newton_its: list = field(default_factory=list)  # Newton steps per slab
    gmres_its: list = field(default_factory=list)  # GMRES iterations per Newton step
    failures: int = 0
    max_res: float = 0.0


class SlabSolver:
    """Newton solver for the slab residual.

    linear: 'dense' (LU of exact J), 'sparse' (sparse LU of the same J) or 'gmres'; precond: None or 'bj' (element-block Jacobi).
    """

    def __init__(self, dg: SpaceTimeDG, linear="dense", precond=None, newton_tol=1e-12,
                 max_newton=30, gmres_rtol=1e-10, gmres_restart=60, gmres_maxiter=40):
        self.dg, self.linear, self.precond = dg, linear, precond
        self.newton_tol, self.max_newton = newton_tol, max_newton
        self.gmres_rtol, self.gmres_restart, self.gmres_maxiter = gmres_rtol, gmres_restart, gmres_maxiter
        self.stats = SolveStats()
        self._lu_cache = {}

    def _linear_solve(self, qf, Qprev, dt, rhs):
        dg = self.dg
        if self.linear == "dense":
            if dg.flux.linear:
                key = dt
                if key not in self._lu_cache:
                    self._lu_cache[key] = lu_factor(dg.jacobian_dense(qf, Qprev, dt))
                return lu_solve(self._lu_cache[key], rhs), 0
            return np.linalg.solve(dg.jacobian_dense(qf, Qprev, dt), rhs), 0
        if self.linear == "sparse":  # same J, sparse direct LU (used for large convergence studies)
            return spla.splu(dg.jacobian_sparse(qf, Qprev, dt)).solve(rhs), 0
        op = spla.LinearOperator((dg.ndof,) * 2, matvec=lambda v: dg.jvp(qf, Qprev, dt, v), dtype=float)
        M = None
        if self.precond == "bj":
            key = ("bj", dt) if dg.flux.linear else None
            if key is not None and key in self._lu_cache:
                Binv = self._lu_cache[key]
            else:
                Binv = np.linalg.inv(dg.jacobian_blocks(qf, Qprev, dt))
                if key is not None:
                    self._lu_cache[key] = Binv
            shp = (dg.Ne, dg.m_loc)
            M = spla.LinearOperator((dg.ndof,) * 2, matvec=lambda v: np.einsum("eij,ej->ei", Binv, v.reshape(shp)).reshape(-1),
                                    dtype=float)
        count = [0]

        def cb(_):
            count[0] += 1

        x, info = spla.gmres(op, rhs, M=M, rtol=self.gmres_rtol, atol=0.0, restart=self.gmres_restart,
                             maxiter=self.gmres_maxiter, callback=cb, callback_type="pr_norm")
        if info != 0:
            count[0] = -count[0]  # flag non-convergence
        return x, count[0]

    def solve(self, Q0, Qprev, dt):
        dg = self.dg
        qf = Q0.reshape(-1).copy()
        R = dg._res_flat(qf, Qprev, dt)
        rms = lambda r: np.linalg.norm(r) / math.sqrt(r.size)
        nn, its = 0, []
        while rms(R) > self.newton_tol and nn < self.max_newton:
            dq, k = self._linear_solve(qf, Qprev, dt, -R)
            its.append(k)
            lam = 1.0
            for _ in range(12):  # backtracking
                Rn = dg._res_flat(qf + lam * dq, Qprev, dt)
                if rms(Rn) < (1 - 1e-4 * lam) * rms(R) or rms(Rn) <= self.newton_tol:
                    break
                lam *= 0.5
            qf = qf + lam * dq
            R = Rn
            nn += 1
        if rms(R) > self.newton_tol:
            self.stats.failures += 1
        self.stats.newton_its.append(nn)
        self.stats.gmres_its.extend(its)
        self.stats.max_res = max(self.stats.max_res, rms(R))
        return qf.reshape(Q0.shape)


# --------------------------------------------------------------------------
# Problems and driver
# --------------------------------------------------------------------------
def make_problem(name):
    if name == "advection":
        u0 = lambda x: np.sin(2 * np.pi * x) + 0.3 * np.cos(4 * np.pi * x)
        return Advection(1.0), u0, 1.0, 1.0  # flux, u0, amax, T
    if name == "burgers":
        u0 = lambda x: 0.5 + 0.25 * np.sin(2 * np.pi * x)  # shock at t = 1/(0.25*2*pi) ~ 0.64
        return Burgers(), u0, 0.75, 0.3
    raise ValueError(name)


def run(problem, N, Ne, cfl, linear="dense", precond=None, T=None, pad=None, nsteps=None, pad_mode="galerkin", **kw):
    """Advance to final time with slabs of dt = T/ceil(T amax/(cfl dx)) (<= nominal CFL)."""
    flux, u0, amax, Tdef = make_problem(problem)
    T = Tdef if T is None else T
    dg = SpaceTimeDG(N, Ne, flux, pad=pad, pad_mode=pad_mode)
    if nsteps is None:
        nsteps = max(1, math.ceil(T * amax / (cfl * dg.dx) - 1e-12))
    dt = T / nsteps
    solver = SlabSolver(dg, linear=linear, precond=precond, **kw)
    trace = dg.initial_trace(u0)
    m0, e0 = dg.mass(trace), dg.energy(trace)
    for _ in range(nsteps):
        Q0 = np.repeat(trace[:, None, :], N + 1, axis=1)  # constant-in-time predictor
        Q = solver.solve(Q0, trace, dt)
        trace = Q[:, 0, :]  # tau=+1 trace
    err = dg.l2_error(trace, lambda x: flux.exact(x, T, u0))
    return dict(trace=trace, err=err, nsteps=nsteps, dt=dt, mass_err=dg.mass(trace) - m0, energy_change=dg.energy(trace) - e0,
                stats=solver.stats, dg=dg)


# --------------------------------------------------------------------------
# Time-DG endpoint check: y' = lambda y
# --------------------------------------------------------------------------
def time_dg_step(N, z, yprev=1.0):
    """One DG(N) time step of y' = lambda y with z = lambda*dt (same lifting/derivative operators)."""
    o = ChebOps(N)
    D = np.stack([o.diff(e) for e in np.eye(N + 1)], axis=1)  # D[j,m] = d/dtau of nodal basis m at node j
    A = D + np.outer(o.lift_minus, np.eye(N + 1)[N]) - 0.5 * z * np.eye(N + 1)
    y = np.linalg.solve(A, o.lift_minus * yprev)
    return y[0]  # tau=+1


def pade(L, M, z):
    """Pade (L,M) approximant of exp(z): numerator degree L, denominator degree M."""
    f = math.factorial
    p = sum(f(L + M - j) * f(L) / (f(L + M) * f(j) * f(L - j)) * z**j for j in range(L + 1))
    q = sum(f(L + M - k) * f(M) / (f(L + M) * f(k) * f(M - k)) * (-z) ** k for k in range(M + 1))
    return p / q


def time_dg_ode(N, g, dg, y0, T, nsteps, tol=1e-15, pad=None):
    """DG(N) in time for y' = g(y) with CGL-collocated nonlinearity, same operators as the PDE slab.

    Slab equation: D y + l-(y_N - yprev) - (dt/2) g(y) = 0 at tau nodes; Newton with exact Jacobian.
    Returns y(T) (the tau=+1 value of the last slab).
    """
    o = ChebOps(N)
    D = np.stack([o.diff(e) for e in np.eye(N + 1)], axis=1)
    EN = np.zeros((N + 1, N + 1))
    EN[:, N] = o.lift_minus
    Epad = o.pad_matrices(pad) if pad else None
    dt = T / nsteps
    y_prev = y0
    for _ in range(nsteps):
        y = np.full(N + 1, y_prev)
        for _it in range(50):
            if pad:
                E, P = Epad
                gy = P @ g(E @ y)
                Jg = P @ (dg(E @ y)[:, None] * E)
            else:
                gy, Jg = g(y), np.diag(dg(y))
            R = D @ y + o.lift_minus * (y[N] - y_prev) - 0.5 * dt * gy
            if np.max(np.abs(R)) < tol:
                break
            J = D + EN - 0.5 * dt * Jg
            y = y - np.linalg.solve(J, R)
        y_prev = y[0]
    return y_prev
