"""Shared model and solvers for the T8 check scripts (docs/theory/T8-steady-state.md).

Model: quasi-1D Euler (perfect gas, constant area) on a closed ring, discretized as in T1:
Chebyshev coefficients per element, CGL collocation of the nonlinear terms, strong form with the
Legendre-test liftings l^+/l^- of t1_common, Rusanov fluctuations at the element faces. Sources:
a pump (momentum source with a head curve, and its work), wall friction, two form losses, gravity
along a closed elevation profile, a heater with prescribed power and a cooler with a heat transfer
coefficient towards a sink temperature. This is the "small pumped loop with a heat source and
sink" of issue #86. It is a verification vehicle, not the stdg kernels.

Unknown layout: w[e, c, j] = Chebyshev coefficient j of component c (rho, m = rho u, E) on
element e, flattened in C order; border unknowns (a mass-source multiplier, calibration
parameters) are appended after the field unknowns.

Every function of the state is written so that it accepts complex arguments (no abs/max on
complex numbers): Jacobians are complex-step derivatives, exact to round-off.

Solver emulation: `kinsol` reproduces the stopping logic of KINSOL 7.9.0 that the chapter uses
(initial-guess test 0.01*fnormtol, fnormtol = u^(1/3) on the scaled max norm, backtracking line
search with alpha = 1e-4, at most 200 iterations) with exact linear solves. It is an emulation in
Python, not KINSOL.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t1_common import alt_tr, cgl, check, dmat, finish, lift, ones_tr, vander  # noqa: E402,F401

UROUND = np.finfo(float).eps
FNORMTOL = UROUND ** (1.0 / 3.0)   # KINSOL default
SCSTEPTOL = UROUND ** (2.0 / 3.0)  # KINSOL default
GAMMA = 1.4
NOPS = 200                          # declared operation count of one residual entry (D17)
UR = 0.5 * UROUND                    # unit round-off of gamma_n, as in stdg/solver/scaling.hpp
GAMMA_N = NOPS * UR / (1.0 - NOPS * UR)


def cabs(z):
    """|z| for real z, continued analytically for the complex step."""
    return np.where(np.real(z) >= 0, z, -z)


def cmax(a, b):
    return np.where(np.real(a) >= np.real(b), a, b)


class Loop:
    """Closed loop. Parameters that the checks vary are attributes; see __init__."""

    def __init__(self, K=16, N=3, length=16.0, height=4.0, g=0.02, pump_head=0.03,
                 pump_m0=0.12, heat=0.012, t_sink=0.9, cf=0.02):
        self.K, self.N, self.L = K, N, length
        self.ds = length / K
        self.n1 = N + 1
        self.nf = 3 * K * self.n1
        self.V = vander(N)                      # coefficients -> CGL values
        self.Vi = np.linalg.inv(self.V)
        self.D = dmat(N)
        self.lp, self.lm = lift(N, +1), lift(N, -1)
        self.trp, self.trm = ones_tr(N), alt_tr(N)
        x = cgl(N)
        self.s = (np.arange(K)[:, None] + 0.5 * (1.0 + x[None, :])) * self.ds   # nodes [e, k]
        self.height, self.g = height, g
        # tangential gravity -g dz/ds for z = (H/2)(1 - cos(2 pi s / L))
        self.gs = -g * (height / 2.0) * (2 * np.pi / length) * np.sin(2 * np.pi * self.s / length)
        # component layout (element indices), fractions of the ring
        f = lambda a, b: np.arange(int(round(a * K)), int(round(b * K)))
        self.el_heat = f(1 / 16, 4 / 16)        # rising leg
        self.el_cool = f(9 / 16, 12 / 16)       # descending leg
        self.el_pump = f(13 / 16, 15 / 16)
        self.el_node = int(round(6 / 16 * K))   # pressure point / mass border
        self.pump_head, self.pump_m0, self.heat, self.t_sink, self.cf = pump_head, pump_m0, heat, t_sink, cf
        # calibration parameters theta = (K_cool, K_heat, h_cool) and their start values
        self.theta0 = np.array([4.0, 4.0, 0.08])
        self.p_set = 1.0

    # ---- helpers
    def ind(self, els):
        z = np.zeros(self.K)
        z[els] = 1.0 / (len(els) * self.ds)     # indicator / segment length
        return z[:, None]

    def shape(self, w):
        return w.reshape(w.shape[:-1] + (self.K, 3, self.n1))

    def rest_state(self, rho=1.0, p=1.0):
        """Uniform density and pressure, zero velocity (not hydrostatic if g != 0)."""
        w = np.zeros((self.K, 3, self.n1))
        w[:, 0, 0] = rho
        w[:, 2, 0] = p / (GAMMA - 1.0)
        return w.ravel()

    # ---- steady (spatial) residual G(w; theta, lam): dw/dt = -G.
    # w may carry leading batch dimensions; theta[..., 3] and lam[...] broadcast against them.
    def G(self, w, theta=None, lam=0.0, k_res=0.0):
        th = np.asarray(self.theta0 if theta is None else theta)
        lam = np.asarray(lam)[..., None, None]
        th0, th1, th2 = (th[..., i][..., None, None] for i in range(3))
        c = self.shape(w)
        qn = np.einsum('kj,...ecj->...eck', self.V, c)       # nodal values [e, c, k]
        rho, m, E = qn[..., 0, :], qn[..., 1, :], qn[..., 2, :]
        u = m / rho
        p = (GAMMA - 1.0) * (E - 0.5 * m * u)
        f = np.stack([m, m * u + p, (E + p) * u], axis=-2)   # [e, c, k]
        fhat = np.einsum('jk,...eck->...ecj', self.Vi, f)    # coefficients of I_N f
        vol = np.einsum('ij,...ecj->...eci', self.D, fhat)
        # face e+1/2: left state = own trace at xi = +1, right state = neighbour's trace at xi = -1
        qL = np.einsum('j,...ecj->...ec', self.trp, c)
        qR = np.roll(np.einsum('j,...ecj->...ec', self.trm, c), -1, axis=-2)
        fl, sl = self._point_flux(qL)
        fr, sr = self._point_flux(qR)
        smax = cmax(sl, sr)[..., None]
        fnum = 0.5 * (fl + fr) - 0.5 * smax * (qR - qL)      # Rusanov
        Dm = fnum - fl                                       # D^- at e+1/2, into element e
        Dp = np.roll(fr - fnum, 1, axis=-2)                  # D^+ at e-1/2, into element e
        res = (2.0 / self.ds) * (vol + Dm[..., None] * self.lp + Dp[..., None] * self.lm)
        # sources at the nodes
        T = p / rho
        loss = (self.cf + th0 * self.ind(self.el_cool) + th1 * self.ind(self.el_heat)) * 0.5 * m * cabs(m) / rho
        pump = self.pump_head * self.ind(self.el_pump) * (1.0 - (m / self.pump_m0) ** 2)
        s_mass = lam * self.ind([self.el_node]) + 0.0 * rho
        s_mom = pump - loss + rho * self.gs
        s_en = pump * u + m * self.gs + self.heat * self.ind(self.el_heat) - th2 * self.ind(self.el_cool) * (T - self.t_sink)
        # the border mass source carries the enthalpy of the reference state (p_set, T = 1);
        # a mass source without energy does not change the pressure of a fluid at rest
        s_en = s_en + s_mass * self.p_set * GAMMA / (GAMMA - 1.0)
        if k_res:
            # open variant: exchange with a reservoir at (p_set, T = 1) in the node element
            ex = k_res * self.ind([self.el_node]) * (self.p_set - p)
            s_mass = s_mass + ex
            s_en = s_en + ex * GAMMA / (GAMMA - 1.0)
        S = np.stack([s_mass, s_mom, s_en], axis=-2)         # [e, c, k]
        res = res - np.einsum('jk,...eck->...ecj', self.Vi, S)
        return res.reshape(w.shape)

    @staticmethod
    def _point_flux(q):
        rho, m, E = q[..., 0], q[..., 1], q[..., 2]
        u = m / rho
        p = (GAMMA - 1.0) * (E - 0.5 * m * u)
        return np.stack([m, m * u + p, (E + p) * u], axis=-1), cabs(u) + np.sqrt(GAMMA * p / rho)

    # ---- observables (complex-safe, batch-capable)
    def at_face(self, w, e):
        """(rho, m, p, T) at the left face of element e (own trace)."""
        q = np.einsum('j,...cj->...c', self.trm, self.shape(w)[..., e % self.K, :, :])
        u = q[..., 1] / q[..., 0]
        p = (GAMMA - 1.0) * (q[..., 2] - 0.5 * q[..., 1] * u)
        return q[..., 0], q[..., 1], p, p / q[..., 0]

    def face_mass_flux(self, w, e):
        """Numerical (Rusanov) mass flux at the left face of element e: the conserved flow."""
        c = self.shape(w)
        qL = np.einsum('j,...cj->...c', self.trp, c[..., (e - 1) % self.K, :, :])
        qR = np.einsum('j,...cj->...c', self.trm, c[..., e % self.K, :, :])
        (fl, sl), (fr, sr) = self._point_flux(qL), self._point_flux(qR)
        return 0.5 * (fl[..., 0] + fr[..., 0]) - 0.5 * cmax(sl, sr) * (qR[..., 0] - qL[..., 0])

    def targets(self, w):
        """(mass flow at the node, pressure drop over the heater, temperature after the cooler).

        The flow is the numerical flux of the face, which is the same at every face of a steady
        state (T1 Prop 3.3); the trace of the polynomial m is not (T8 Remark 7.3)."""
        mdot = self.face_mass_flux(w, self.el_node)
        p_in = self.at_face(w, self.el_heat[0])[2]
        p_out = self.at_face(w, self.el_heat[-1] + 1)[2]
        t_cold = self.at_face(w, self.el_cool[-1] + 1)[3]
        return np.stack([mdot, p_in - p_out, t_cold], axis=-1)

    def mass(self, w):
        """Total mass: sum over elements of (ds/2) int rho dxi."""
        from t1_common import int_T
        return 0.5 * self.ds * np.sum(self.shape(w)[..., 0, :] @ int_T(self.N), axis=-1)

    def magnitudes(self, w):
        """D17 magnitude U of every field unknown: rho * (1, c, c^2), element means."""
        c = self.shape(np.real(w))
        rho = c[:, 0, 0]
        p = (GAMMA - 1.0) * (c[:, 2, 0] - 0.5 * c[:, 1, 0] ** 2 / rho)
        cs = np.sqrt(GAMMA * p / rho)
        U = np.stack([rho, rho * cs, rho * cs ** 2], axis=1)[:, :, None] * np.ones(self.n1)
        return U.ravel()


# ---------------------------------------------------------------- systems with borders
class System:
    """H(x) = 0 with x = (w, lam?, theta_active?). Rows: G, pressure constraint, calibration rows.

    border='lam'   : closed ring, unknown mass source lam, row p(node) = p_set
    border='open'  : ring connected to a reservoir (no extra unknown)
    border=None    : closed ring, no constraint (singular steady Jacobian)
    calib          : indices of the calibrated parameters (K_cool, K_heat, h_cool)
    targets        : target index of each calibrated parameter (default: the same index;
                     targets are flow, heater pressure drop, temperature after the cooler)
    orient         : sign of each calibration row, indexed by target
    """

    def __init__(self, loop, border='lam', calib=(), ybar=None, orient=None, theta=None, k_res=0.5,
                 targets=None, massless=False):
        self.lp, self.border, self.calib = loop, border, tuple(calib)
        self.tg = self.calib if targets is None else tuple(targets)   # target index of each pair
        self.massless = massless                                      # calibration rows without pseudo-mass
        self.ybar = np.zeros(3) if ybar is None else np.asarray(ybar, float)
        self.orient = np.ones(3) if orient is None else np.asarray(orient, float)
        self.theta_fixed = loop.theta0.copy() if theta is None else np.asarray(theta, float).copy()
        self.k_res = k_res if border == 'open' else 0.0
        self.nf = loop.nf
        self.nb = (1 if border == 'lam' else 0) + len(self.calib)
        self.n = self.nf + self.nb

    def split(self, x):
        w = x[..., :self.nf]
        i = self.nf
        lam = 0.0
        if self.border == 'lam':
            lam = x[..., i]
            i += 1
        th = np.broadcast_to(self.theta_fixed, x.shape[:-1] + (3,)).astype(x.dtype).copy()
        for j, c in enumerate(self.calib):
            th[..., c] = x[..., i + j]
        return w, lam, th

    def pack(self, w, lam=0.0, theta=None):
        th = self.theta_fixed if theta is None else theta
        ext = ([lam] if self.border == 'lam' else []) + [th[c] for c in self.calib]
        return np.concatenate([w, np.array(ext, dtype=float)])

    def H(self, x):
        w, lam, th = self.split(x)
        rows = [self.lp.G(w, th, lam, self.k_res)]
        if self.border == 'lam':
            rows.append((self.lp.at_face(w, self.lp.el_node)[2] - self.lp.p_set)[..., None])
        if self.calib:
            y = self.lp.targets(w)
            rows.append(np.stack([self.orient[c] * (y[..., c] - self.ybar[c]) for c in self.tg], axis=-1))
        return np.concatenate(rows, axis=-1)

    def magnitudes(self, x):
        """D17 magnitude U: fields as in Loop.magnitudes; other unknowns: their own magnitude."""
        w, lam, th = self.split(np.real(x))
        ext = []
        if self.border == 'lam':
            ext.append(1.0)   # mass source: no own magnitude at the root (lam = 0); unit of rho*c/L
        ext += [abs(th[c]) for c in self.calib]
        return np.concatenate([self.lp.magnitudes(w), np.array(ext)])


def jacobian(fun, x, h=1e-30):
    """Complex-step Jacobian (exact to round-off for the complex-safe residuals of this file).

    `fun` must accept a batch of states (leading dimension)."""
    n = x.size
    xp = np.tile(x.astype(complex), (n, 1))
    xp[np.arange(n), np.arange(n)] += 1j * h
    return np.imag(fun(xp)).T / h


# ---------------------------------------------------------------- D17 scaling and KINSOL logic
def d17_scales(F0, J, U, fields):
    """u_scale = 1/U; f_scale = 1/S, S = max(B, 100 gamma_n T / u^(1/3)); B per field, T per row.

    F0: residual of the canonical predictor (the start state); fields: integer label per row.
    Returns (S, T)."""
    T = np.abs(J) @ U
    B = np.zeros_like(T)
    for f in np.unique(fields):
        sel = fields == f
        B[sel] = np.max(np.abs(F0[sel]))
    return np.maximum(B, 100.0 * GAMMA_N * T / FNORMTOL), T


def field_labels(sys_):
    lab = np.tile(np.repeat(np.arange(3), sys_.lp.n1), sys_.lp.K)
    return np.concatenate([lab, 3 + np.arange(sys_.nb)])


def kinsol(fun, x0, S, U, jac=None, maxit=200):
    """Line-search Newton with KINSOL's default stopping logic. Returns (x, flag, iterations).

    flag: 'initial_guess_ok', 'success', 'maxiter', 'linesearch', 'singular', 'nonfinite'."""
    x = x0.copy()
    F = fun(x)
    if not np.all(np.isfinite(F)):
        return x, 'nonfinite', 0
    fmax = np.max(np.abs(F / S))
    if fmax <= 0.01 * FNORMTOL:
        return x, 'initial_guess_ok', 0
    for it in range(1, maxit + 1):
        J = jac(x) if jac is not None else jacobian(fun, x)
        try:
            dx = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            return x, 'singular', it
        if not np.all(np.isfinite(dx)):
            return x, 'singular', it
        f0 = 0.5 * np.sum((F / S) ** 2)
        slope = np.sum((F / S) * ((J @ dx) / S))
        lam = 1.0
        while True:
            xn = x + lam * dx
            with np.errstate(all='ignore'):
                Fn = fun(xn)
            ok = np.all(np.isfinite(Fn)) and np.all(_admissible(xn))
            if ok and 0.5 * np.sum((Fn / S) ** 2) <= f0 + 1e-4 * lam * slope:
                break
            lam *= 0.5
            if lam * np.max(np.abs(dx) / U) < SCSTEPTOL:
                return x, 'linesearch', it
        x, F = xn, Fn
        if np.max(np.abs(F / S)) <= FNORMTOL:
            return x, 'success', it
    return x, 'maxiter', maxit


_ADM = {}


def _admissible(x):
    """rho > 0 and p > 0 at the element means, if a loop has been registered."""
    lp = _ADM.get('loop')
    if lp is None:
        return True
    c = lp.shape(x[:lp.nf])
    rho = c[:, 0, 0]
    p = (GAMMA - 1.0) * (c[:, 2, 0] - 0.5 * c[:, 1, 0] ** 2 / rho)
    return (rho > 0) & (p > 0)


def register(loop):
    _ADM['loop'] = loop


# ---------------------------------------------------------------- the steady driver of T8
def steady_test(sys_, x):
    """Certification (T8 Def. 5.1): KINSOL's initial-guess test on the unshifted residual with
    the D17 scaling of x itself. Returns (passed, rho) with rho = max |H_i| / T_i."""
    F = sys_.H(x)
    J = jacobian(sys_.H, x)
    U = sys_.magnitudes(x)
    S, T = d17_scales(F, J, U, field_labels(sys_))
    return bool(np.max(np.abs(F / S)) <= 0.01 * FNORMTOL), float(np.max(np.abs(F) / T)), F, J, U, T


def ptc(sys_, x0, dtau0=0.5, max_steps=400, rule='kantorovich', mass=None, log=None):
    """Pseudo-transient continuation of T8 Section 4 (Algorithm 4.8).

    Pseudo-step k: KINSOL logic on H(x) + (M_k / dtau_k)(x - x_k) = 0 with M_k = diag(T/U) and the
    D17 scaling of x_k. dtau_0 = 1/2. Accepted step: dtau <- dtau max(1, 1/(2 sqrt(Theta_k))), Theta_k the
    relative linearization defect of the step (rule='kantorovich'), or switched evolution
    relaxation dtau <- dtau rho_k / rho_{k+1} (rule='ser'). Failed solve: dtau <- dtau / 2.
    Stops when the certification test passes. Returns (x, info)."""
    x = x0.copy()
    dtau = dtau0
    info = dict(steps=0, rejected=0, newton=0, dtau=[], rho=[], theta=[], flag='max_steps')
    ok, rho, F, J, U, T = steady_test(sys_, x)
    lab = field_labels(sys_)
    while True:
        info['rho'].append(rho)
        if log:
            log(info['steps'], dtau, rho)
        if ok:
            info['flag'] = 'certified'
            break
        if info['steps'] >= max_steps:
            break
        M = T / U if mass is None else mass(T, U)
        if getattr(sys_, 'massless', False) and sys_.calib:
            M = M.copy()
            M[-len(sys_.calib):] = 0.0
        shift = M / dtau
        S, _ = d17_scales(F, J + np.diag(shift), U, lab)
        if np.max(np.abs(F / S)) <= 0.01 * FNORMTOL:
            # the shifted problem is solved to round-off by x_k itself: continue without the shift
            dtau, shift = np.inf, 0.0 * shift
            S, _ = d17_scales(F, J, U, lab)
        xk = x
        fun = lambda y: sys_.H(y) + shift * (y - xk)
        jac = lambda y: jacobian(sys_.H, y) + np.diag(shift)
        xn, flag, its = kinsol(fun, xk, S, U, jac=jac)
        info['newton'] += its
        if flag != 'success':
            info['rejected'] += 1
            dtau *= 0.5
            if dtau * rho < SCSTEPTOL:
                info['flag'] = 'stalled'
                break
            continue
        Fn = sys_.H(xn)
        theta = np.linalg.norm((Fn - F - J @ (xn - xk)) / S) / np.linalg.norm(F / S)
        info['dtau'].append(dtau)
        info['theta'].append(theta)
        x = xn
        info['steps'] += 1
        ok, rho_new, F, J, U, T = steady_test(sys_, x)
        if rule == 'ser':
            dtau *= rho / rho_new
        else:
            dtau *= max(1.0, 0.5 / np.sqrt(theta)) if theta > 0 else np.inf
        rho = rho_new
    return x, info


def newton_direct(sys_, x0, repeat=5):
    """Direct solve: KINSOL logic on the unshifted residual, repeated until the certification
    test passes (at most `repeat` solves). Returns (x, flags, iterations)."""
    x, flags, its = x0.copy(), [], 0
    for _ in range(repeat):
        ok, rho, F, J, U, T = steady_test(sys_, x)
        if ok:
            flags.append('initial_guess_ok')
            break
        S, _ = d17_scales(F, J, U, field_labels(sys_))
        x, flag, k = kinsol(sys_.H, x, S, U)
        flags.append(flag)
        its += k
        if flag != 'success':
            break
    return x, flags, its


def calibrate(sys_c, x_start):
    """Stage 2 of T8 Algorithm 8.7: bordered solve from a steady state of the start parameters.

    Direct solves (newton_direct) on the bordered system; if one fails, the targets are approached
    along ybar(s) = y_0 + s (ybar - y_0), s from 0 to 1: every solve attempts the whole remaining
    interval and the increment is halved after a failure. Returns (x, info)."""
    ybar = sys_c.ybar.copy()
    y0 = np.real(sys_c.lp.targets(sys_c.split(x_start)[0]))
    x, s, ds = x_start.copy(), 0.0, 1.0
    info = dict(solves=0, failures=0, newton=0, flag='failed', path=[0.0])
    while s < 1.0:
        s_try = min(1.0, s + ds)
        sys_c.ybar = y0 + s_try * (ybar - y0)
        xt, flags, its = newton_direct(sys_c, x)
        info['solves'] += 1
        info['newton'] += its
        if flags[-1] == 'initial_guess_ok':
            x, s = xt, s_try
            info['path'].append(s)
            ds = 1.0 - s
        else:
            info['failures'] += 1
            ds *= 0.5
            if ds < SCSTEPTOL:
                break
    sys_c.ybar = ybar
    if s >= 1.0:
        info['flag'] = 'certified'
    return x, info


# ---------------------------------------------------------------- time DG on top of G
def time_ops(Nt):
    """(L_tau, lhat^-, V_tau, V_tau^-1, row of ones) of T1 (4.1) for degree Nt."""
    if Nt == 0:                                  # cgl(0) is undefined; P_0: l^- = 1/2, D = 0
        return np.array([[0.5]]), np.array([0.5]), np.ones((1, 1)), np.ones((1, 1)), np.ones(1)
    D = dmat(Nt)
    lm = lift(Nt, -1)
    Lt = D + np.outer(lm, alt_tr(Nt))
    V = vander(Nt)
    return Lt, lm, V, np.linalg.inv(V), ones_tr(Nt)


def slab_residual(Gfun, Uc, uprev, dt, Nt):
    """T1 (2.3) for d/dt u + G(u) = 0: Uc[..., k, :] is the tau-Chebyshev coefficient k.

    R = L_tau U - lhat^- u_prev + (dt/2) I^tau[G(U(tau_k))], collocated at the CGL nodes in tau.
    Gfun must accept leading batch dimensions."""
    Lt, lm, V, Vi, _ = time_ops(Nt)
    nodal = np.einsum('kj,...jn->...kn', V, Uc)
    Gn = Gfun(nodal)
    return (np.einsum('kj,...jn->...kn', Lt, Uc) - lm[:, None] * uprev
            + 0.5 * dt * np.einsum('kj,...jn->...kn', Vi, Gn))


def slab_solve(Gfun, uprev, dt, Nt, maxit=30):
    """Newton solve of one slab from the constant predictor; returns (coefficients, end value).

    Iterates until the Newton update no longer decreases (round-off)."""
    n = uprev.size
    y = np.zeros((Nt + 1, n))
    y[0] = uprev
    y = y.ravel()
    fun = lambda z: slab_residual(Gfun, z.reshape(z.shape[:-1] + (Nt + 1, n)), uprev, dt, Nt).reshape(z.shape)
    last = np.inf
    for _ in range(maxit):
        dy = np.linalg.solve(jacobian(fun, y), -fun(y))
        step = np.max(np.abs(dy))
        if step >= last and step < 1e-9 * np.max(np.abs(uprev)):
            break
        y, last = y + dy, step
    Uc = y.reshape(Nt + 1, n)
    return Uc, time_ops(Nt)[4] @ Uc
