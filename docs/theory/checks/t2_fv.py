"""First-order path-conservative finite-volume helper for the T2 scheme-level checks (float64).

Not a solver: a minimal explicit scheme used to test *properties* of the fluctuation design of T2 Sec. 9.9
(Remark 9.6) and of the trace-liquid lock of T2 Sec. 2.7, at the level of one or a few time steps.

Fluctuations (primitive linear path, w = (alpha_l, rho_k, u_k, p_k, A)):
    D^{+-} = 1/2 [ f(w_R) - f(w_L) + int_0^1 B(q(w(t))) Q_w(w(t)) dw dt ]  +-  1/2 P,
    P = Q_w(wbar) Phi(Jw(wbar)) dw          ('absJ': Phi = |Jw|, 'poly': Phi = Jw^2 / s)
    P = s_max (q_R - q_L)                     ('rusanov')
The path integral uses 3-point Gauss-Legendre (exact for the C1 integrand, degree <= 3, Prop. 9.2).

Relaxation (T2 Definition 4.1, T-weighted interface values, alpha-scaled rates) with the optional
trace-liquid lock of T2 Sec. 2.7 (gas-gas pressure and velocity relaxation at rate omega(alpha_1)/tau_star),
advanced by implicit Euler (Newton, finite-difference Jacobian).
"""
import math
import numpy as np
from t2_model import SG_PARAMS

GL3 = [(0.5 - 0.5 * math.sqrt(0.6), 5 / 18), (0.5, 8 / 18), (0.5 + 0.5 * math.sqrt(0.6), 5 / 18)]


class Scheme:
    def __init__(self, P, scale=None):
        self.P = P
        self.n, self.N = P.n, P.N
        self.scale = scale  # characteristic magnitudes of w, for the eigen-decomposition

    def _absfun(self, Jw, kind):
        n = self.N
        S = np.diag(self.scale) if self.scale is not None else np.eye(n)
        Si = np.linalg.inv(S)
        Js = Si @ Jw @ S
        if kind == "absJ":
            # Sylvester / Lagrange interpolation of |x| on the clustered (real) spectrum: Phi = p(Js) with
            # p(mu_c) = |mu_c|.  Needs only diagonalisability (Prop. 5.2), no eigenvector inverse; if 0 is in
            # the spectrum, p(0) = 0, so Phi annihilates ker Jw exactly (rest states, Remark 9.6).
            lam = np.sort(np.linalg.eigvals(Js).real)
            s = max(np.max(np.abs(lam)), 1e-300)
            mus = []
            for x in lam:
                if not mus or abs(x - mus[-1][-1]) > 1e-7 * s:
                    mus.append([x])
                else:
                    mus[-1].append(x)
            mus = [float(np.mean(c)) for c in mus]
            if min(abs(m) for m in mus) < 1e-7 * s:
                mus = [0.0 if abs(m) < 1e-7 * s else m for m in mus]
            I = np.eye(n)
            Phi = np.zeros((n, n))
            for c, mc in enumerate(mus):
                if mc == 0.0:
                    continue
                Pc = I.copy()
                for j, mj in enumerate(mus):
                    if j != c:
                        Pc = Pc @ (Js - mj * I) / (mc - mj)
                Phi = Phi + abs(mc) * Pc
        elif kind == "poly":
            s = np.max(np.abs(np.linalg.eigvals(Js)))
            Phi = Js @ Js / s
        else:
            raise ValueError(kind)
        return S @ Phi @ Si

    def smax(self, w):
        return max(abs(w[self.n - 1 + 3 * k + 1]) + self.P.c(k, w) for k in range(self.n))

    def fluct(self, wL, wR, kind):
        P = self.P
        dw = wR - wL
        cen = P.f(wR) - P.f(wL)
        for t, g in GL3:
            wt = wL + t * dw
            cen = cen + g * (P.B(wt) @ (P.Qw(wt) @ dw))
        if kind == "rusanov":
            diss = max(self.smax(wL), self.smax(wR)) * (P.q(wR) - P.q(wL))
        elif kind == "none":
            diss = 0 * cen
        else:
            wb = 0.5 * (wL + wR)
            diss = P.Qw(wb) @ (self._absfun(P.Jw(wb), kind) @ dw)
        return 0.5 * (cen - diss), 0.5 * (cen + diss)   # (D^-, D^+)

    def step(self, W, dt, dx, kind):
        """One explicit step on cells W (list of w); transmissive ends."""
        Q = [self.P.q(w) for w in W]
        Wg = [W[0]] + list(W) + [W[-1]]
        for i in range(len(Wg) - 1):
            Dm, Dp = self.fluct(Wg[i], Wg[i + 1], kind)
            if i - 1 >= 0:
                Q[i - 1] = Q[i - 1] - dt / dx * Dm
            if i < len(W):
                Q[i] = Q[i] - dt / dx * Dp
        return [self.P.w_of_q(q) for q in Q]

    def max_speed(self, W):
        return max(self.smax(w) for w in W)


# ----------------------------------------------------------------------- relaxation (SG only, fast formulas)

class Relax:
    """Relaxation sources of T2 Def. 4.1 (pressure P and velocity U processes only) for an SG model.

    kP[(k,l)], kU[(k,l)]: alpha-scaled coefficients, K = kappa alpha_k alpha_l (0-based phase indices).
    lock = (alpha_star, tau_star) or None: adds the trace-liquid lock of T2 Sec. 2.7 to every gas-gas pair,
        K^P_lock = alpha_j alpha_j' omega / (tau_star Z_jj'),  Z_jj' = alpha_j' rho_j c_j^2 + alpha_j rho_j' c_j'^2,
        K^U_lock = omega m_j m_j' / (tau_star (m_j + m_j')),    omega = (alpha_star/alpha_1) exp(-alpha_1/alpha_star).
    """

    def __init__(self, sgnames, kP, kU, lock=None):
        self.sg = [SG_PARAMS[s] for s in sgnames]
        self.n = len(sgnames)
        self.kP, self.kU, self.lock = kP, kU, lock

    def omega(self, a1):
        a_s, _ = self.lock
        return (a_s / a1) * math.exp(-a1 / a_s)

    def prim(self, w):
        n = self.n
        al = [1 - sum(w[:n - 1])] + list(w[:n - 1])
        out = []
        for k in range(n):
            g, pinf, cv, _ = self.sg[k]
            r, u, p = w[n - 1 + 3 * k: n + 2 + 3 * k]
            T = (p + pinf) / ((g - 1) * r * cv)
            c2 = g * (p + pinf) / r
            out.append((al[k], r, u, p, T, c2))
        return out

    def source(self, w):
        """S in q-layout (per unit length, A = w[-1])."""
        n = self.n
        A = w[-1]
        st = self.prim(w)
        dal = [0.0] * n
        dmom = [0.0] * n
        den = [0.0] * n
        pairs = set(self.kP) | set(self.kU)
        if self.lock is not None:
            pairs |= {(j, jj) for j in range(1, n) for jj in range(j + 1, n)}
        for (k, l) in pairs:
            ak, rk, uk, pk, Tk, c2k = st[k]
            al_, rl, ul, pl, Tl, c2l = st[l]
            KP = self.kP.get((k, l), 0.0) * ak * al_
            KU = self.kU.get((k, l), 0.0) * ak * al_
            if self.lock is not None and k >= 1 and l >= 1:
                om = self.omega(st[0][0])
                tau = self.lock[1]
                KP += ak * al_ * om / (tau * (al_ * rk * c2k + ak * rl * c2l))
                mk, ml = ak * rk, al_ * rl
                KU += om * mk * ml / (tau * (mk + ml))
            xi = KP * (pk - pl)                       # alpha_k += xi
            pi = (Tl * pk + Tk * pl) / (Tk + Tl)
            f = KU * (ul - uk)                        # (m u)_k += f
            V = (Tl * uk + Tk * ul) / (Tk + Tl)
            dal[k] += xi; dal[l] -= xi
            dmom[k] += f; dmom[l] -= f
            den[k] += -pi * xi + V * f
            den[l] -= -pi * xi + V * f
        S = list(dal[1:])
        for k in range(n):
            S += [0.0, A * dmom[k], A * den[k]]
        S.append(0.0)
        return np.array(S)

    def q(self, w):
        n = self.n
        A = w[-1]
        al = [1 - sum(w[:n - 1])] + list(w[:n - 1])
        out = list(w[:n - 1])
        for k in range(n):
            g, pinf, cv, qq = self.sg[k]
            r, u, p = w[n - 1 + 3 * k: n + 2 + 3 * k]
            e = (p + g * pinf) / ((g - 1) * r) + qq
            m = A * al[k] * r
            out += [m, m * u, m * (e + 0.5 * u * u)]
        out.append(A)
        return np.array(out)

    def implicit(self, P, w0, dt, tol=1e-13, maxit=40):
        """Implicit Euler: q(w) - q(w0) - dt S(w) = 0, Newton in w with FD Jacobian."""
        P = self
        q0 = P.q(w0)
        qs = np.abs(q0) + 1e-300
        qs[:self.n - 1] = 1.0                         # alpha rows: absolute
        w = w0.copy()

        def R(wv):
            return (P.q(wv) - q0 - dt * self.source(wv)) / qs

        r = R(w)
        for it in range(maxit):
            if np.max(np.abs(r)) < tol:
                return w, it
            J = np.zeros((len(w), len(w)))
            a1 = 1 - sum(w[:self.n - 1])
            for i in range(len(w)):
                # alpha columns also move alpha_1 = 1 - sum: step relative to the smallest fraction involved
                h = 1e-7 * (min(abs(w[i]), a1) if i < self.n - 1 else max(abs(w[i]), 1e-12))
                wp = w.copy(); wp[i] += h
                J[:, i] = (R(wp) - r) / h
            dw = np.linalg.solve(J, -r)
            lam = 1.0
            while lam > 1e-6:
                wn = w + lam * dw
                ok = all(wn[:self.n - 1] > 0) and (1 - sum(wn[:self.n - 1])) > 0
                if ok:
                    rn = R(wn)
                    if np.max(np.abs(rn)) < np.max(np.abs(r)) * (1 - 1e-4 * lam) or np.max(np.abs(rn)) < tol:
                        break
                lam *= 0.5
            w, r = wn, rn
        if np.max(np.abs(r)) < 1e-8:
            return w, maxit
        raise RuntimeError("relaxation Newton did not converge: %g" % np.max(np.abs(r)))
