"""First-order path-conservative finite-volume helper for the T2 scheme-level checks (float64).

Not a solver: a minimal explicit scheme used to test *properties* of the fluctuation design of T2 Sec. 9.9
(Remark 9.6) and of the trace-liquid lock of T2 Sec. 2.7, at the level of one or a few time steps.

Fluctuations (primitive linear path, w = (alpha_l, rho_k, u_k, p_k, A)):
    D^{+-} = 1/2 [ f(w_R) - f(w_L) + int_0^1 B(q(w(t))) Q_w(w(t)) dw dt ]  +-  1/2 P,
    P = Q_w(wbar) Phi(Jw(wbar)) dw          ('absJ': Phi = |Jw|, 'poly': Phi = Jw^2 / s)
    P = s_max (q_R - q_L)                     ('rusanov')
The C1 path integral uses 3-point Gauss-Legendre (exact for the C1 integrand, degree <= 3, Prop. 9.2); with
Dalton forces (P.has_G) their face term int_0^1 G(w(t)) dw dt is added with 8-point Gauss-Legendre on the same
primitive path.  Both are reference quadratures of this check script (measurements), not the T2/#29 discretisation,
which uses the closed forms of Prop. 9.2 / Sec. 9.9 (D15).

Relaxation (T2 Definition 4.1, T-weighted interface values, alpha-scaled rates) with the optional
trace-liquid lock of T2 Sec. 2.7 (gas-gas pressure and velocity relaxation at rate omega(alpha_1)/tau_star),
advanced by implicit Euler (Newton, finite-difference Jacobian).
"""
import math
import numpy as np
from t2_model import SG_PARAMS

GL8 = list(zip(*[(0.5 * (x + 1), 0.5 * w) for x, w in zip(*np.polynomial.legendre.leggauss(8))]))
GL8 = [(float(t), float(g)) for t, g in zip(*GL8)]
DEBUG = False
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
        if getattr(P, "has_G", False):
            for t, g in GL8:
                cen = cen + g * (P.G(wL + t * dw) @ dw)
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
        K^U_lock = omega m_j m_j' / (tau_star (m_j + m_j')),
        omega = (alpha_star/abar) exp(-abar/alpha_star),  abar = smooth max(alpha_1, alpha_min) (Def. 2.9, F2).
    ms = D or None: Maxwell-Stefan gas-gas drag K^U_jj' += p x_j x_j' / D (rule (M1)-U, D already capped).
    """

    def __init__(self, sgnames, kP, kU, lock=None, alpha_min=1e-8, ms=None):
        self.sg = [SG_PARAMS[s] for s in sgnames]
        self.n = len(sgnames)
        self.kP, self.kU, self.lock = kP, kU, lock
        self.alpha_min, self.ms = alpha_min, ms

    def abar(self, a1):
        """smooth floor: abar >= alpha_min, abar -> alpha_1 for alpha_1 >> alpha_min, C-infinity."""
        d = a1 - self.alpha_min
        return self.alpha_min + 0.5 * (d + math.sqrt(d * d + self.alpha_min**2))

    def omega(self, a1):
        a_s, _ = self.lock
        ab = self.abar(a1)
        return (a_s / ab) * math.exp(-ab / a_s)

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

    def source(self, w, parts="PU", coeffs=False):
        """S in q-layout (per unit length, A = w[-1]); parts: 'P', 'U' or 'PU'.  coeffs=True: return {pair: K^U}."""
        n = self.n
        A = w[-1]
        st = self.prim(w)
        dal = [0.0] * n
        dmom = [0.0] * n
        den = [0.0] * n
        pairs = set(self.kP) | set(self.kU)
        if self.lock is not None or self.ms is not None:
            pairs |= {(j, jj) for j in range(1, n) for jj in range(j + 1, n)}
        if self.ms is not None:
            Rg = [(self.sg[k][0] - 1) * self.sg[k][2] for k in range(n)]
            Nx = sum(st[k][0] * st[k][1] * Rg[k] for k in range(1, n))
            pg = sum(st[k][0] * st[k][1] * Rg[k] * st[k][4] for k in range(1, n))   # Dalton mixture pressure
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
            if self.ms is not None and k >= 1 and l >= 1:
                KU += pg * (ak * rk * Rg[k] / Nx) * (al_ * rl * Rg[l] / Nx) / self.ms
            if coeffs:
                dal[0] = dal[0] or {}
                dal[0][(k, l)] = (KU, (Tl * uk + Tk * ul) / (Tk + Tl), Tk, Tl)
                continue
            if "P" not in parts:
                KP = 0.0
            if "U" not in parts:
                KU = 0.0
            xi = KP * (pk - pl)                       # alpha_k += xi
            pi = (Tl * pk + Tk * pl) / (Tk + Tl)
            f = KU * (ul - uk)                        # (m u)_k += f
            V = (Tl * uk + Tk * ul) / (Tk + Tl)
            dal[k] += xi; dal[l] -= xi
            dmom[k] += f; dmom[l] -= f
            den[k] += -pi * xi + V * f
            den[l] -= -pi * xi + V * f
        if coeffs:
            return dal[0] or {}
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

    def velocity_step(self, w0, dt):
        """U processes, implicit Euler with K^U frozen at w0: linear in the velocities; the kinetic energy removed
        is put into the internal energies (work at the T-weighted V, plus 1/2 m (du)^2), so total energy is exact."""
        n = self.n
        A = w0[-1]
        st = self.prim(w0)
        K = self.source(w0, coeffs=True)
        m = [A * st[k][0] * st[k][1] for k in range(n)]
        u0 = np.array([st[k][2] for k in range(n)])
        Mx = np.diag(m)
        for (k, l), (KU, V, Tk, Tl) in K.items():
            c = dt * A * KU
            Mx[k, k] += c; Mx[l, l] += c; Mx[k, l] -= c; Mx[l, k] -= c
        u = np.linalg.solve(Mx, np.array(m) * u0)
        de = [0.5 * m[k] * (u[k] - u0[k])**2 for k in range(n)]
        for (k, l), (KU, V, Tk, Tl) in K.items():
            f = dt * A * KU * (u[l] - u[k])           # momentum to k
            Vn = (Tl * u[k] + Tk * u[l]) / (Tk + Tl)
            de[k] += f * (Vn - u[k]); de[l] += -f * (Vn - u[l])
        w = w0.copy()
        for k in range(n):
            g, pinf, cv, qq = self.sg[k]
            i = n - 1 + 3 * k
            r, p = w0[i], w0[i + 2]
            e = (p + g * pinf) / ((g - 1) * r) + qq + de[k] / m[k]
            w[i + 1] = u[k]
            w[i + 2] = (g - 1) * r * (e - qq) - g * pinf
        return w

    def implicit(self, P, w0, dt, tol=1e-13, maxit=40):
        """Implicit Euler, split: U processes linearly implicit (velocity_step), then P processes by Newton
        (FD Jacobian) on q(w) - q(w_U) - dt S_P(w) = 0.  Newton variable for the volume fractions: alpha_2..alpha_{n-1}
        and ln alpha_1 (alpha_n = 1 - sum - alpha_1): a log-type variable for the trace liquid (Def. 2.9 note, D6)."""
        n = self.n
        w0 = self.velocity_step(w0, dt)
        q0 = self.q(w0)
        qs = np.abs(q0) + 1e-300
        qs[:n - 1] = 1.0                              # alpha rows: absolute
        for k in range(n):                            # momentum rows: velocity scale >= 10 m/s
            i0 = n - 1 + 3 * k
            qs[i0 + 1] = max(qs[i0 + 1], 10.0 * qs[i0])

        def to_z(wv):
            z = wv.copy(); z[n - 2] = math.log(1 - sum(wv[:n - 1])); return z

        def to_w(z):
            wv = z.copy(); wv[n - 2] = 1 - sum(z[:n - 2]) - math.exp(z[n - 2]); return wv

        def admissible(z):
            wv = to_w(z)
            return all(wv[:n - 1] > 0) and all(wv[n + 1 + 3 * k] + self.sg[k][1] > 0 for k in range(n))

        def R(z):
            wv = to_w(z)
            return (self.q(wv) - q0 - dt * self.source(wv, "P")) / qs

        z = to_z(w0)
        r = R(z)
        for it in range(maxit):
            if np.max(np.abs(r)) < tol:
                return to_w(z), it
            J = np.zeros((len(z), len(z)))
            for i in range(len(z)):
                if i == n - 2:                        # ln alpha_1
                    h = 1e-7
                elif i < n - 2:
                    h = 1e-7 * min(abs(z[i]), to_w(z)[n - 2])
                elif (i - n + 1) % 3 == 1:            # velocity columns: absolute floor 1 m/s
                    h = 1e-7 * max(abs(z[i]), 1.0)
                elif (i - n + 1) % 3 == 2 and i < len(z) - 1:   # pressure columns: relative to p + p_inf
                    h = 1e-7 * (abs(z[i]) + self.sg[(i - n + 1) // 3][1])
                else:
                    h = 1e-7 * max(abs(z[i]), 1e-12)
                zp = z.copy(); zp[i] += h
                J[:, i] = (R(zp) - r) / h
            dz = np.linalg.solve(J, -r)
            lam = 1.0
            while lam > 1e-6:
                zn = z + lam * dz
                if admissible(zn):
                    rn = R(zn)
                    if np.max(np.abs(rn)) < np.max(np.abs(r)) * (1 - 1e-4 * lam) or np.max(np.abs(rn)) < tol:
                        break
                lam *= 0.5
            z, r = zn, rn
            if DEBUG:
                print("   newton", it, lam, np.max(np.abs(r)), np.argmax(np.abs(r)))
        w = to_w(z)
        if np.max(np.abs(r)) < 1e-8:
            return w, maxit
        raise RuntimeError("relaxation Newton did not converge: %g" % np.max(np.abs(r)))
