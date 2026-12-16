"""Shared symbolic model of the area-averaged n-phase Baer-Nunziato system (T2).

Conventions (match docs/theory/T2-nphase-bn.md, Section 9):
  phases k = 1..n (python index 0..n-1); phase 1 = liquid water, 2 = steam, 3..n = NCG.
  independent volume fractions alpha_2..alpha_n, alpha_1 = 1 - sum_{l>=2} alpha_l.
  conservative state (length 4n):
      q = [alpha_2..alpha_n | (A a_k r_k, A a_k r_k u_k, A a_k r_k E_k)_{k=1..n} | A]
  primitive state used for the symbolic work:
      W = [alpha_2..alpha_n | (rho_k, u_k, e_k)_{k=1..n} | A]
  quasilinear form  q_t + (df/dq + B(q)) q_s = S(q).
  Interfacial force on phase k: M_k = sum_{l>=2} Pt[k,l] d_s alpha_l, with
      Pt[k,l] = p_k (delta_kl - delta_k1) - theta_k (p_l - p_1),
      theta_k = beta_k T_k / sum_m beta_m T_m,   u_I = sum_k beta_k u_k.
  Energy interfacial term = u_I * (momentum interfacial term).
  Wall term: alpha_k p_k d_s A in phase-k momentum.

EOS: 'generic' (entropy function S_k(rho,e), T = 1/S_e, p = -rho^2 S_rho / S_e)
     or 'sg' (stiffened gas  p = (g-1) rho (e-q) - g pinf,  T = (p+pinf)/((g-1) rho cv),
              s = cv log((p+pinf)/rho^g)).
"""
import sys
import sympy as sp
import mpmath as mp

mp.mp.dps = 50

# Illustrative stiffened-gas parameters (gamma, pinf [Pa], cv [J/kg/K], q [J/kg]).
# Values of the order used for water/steam in the stiffened-gas literature; the
# checks do not depend on them (any admissible values give the same PASS/FAIL).
SG_PARAMS = {
    "water": (2.35, 1.0e9, 1816.0, -1167.0e3),
    "steam": (1.43, 0.0, 1040.0, 2030.0e3),
    "n2":    (1.40, 0.0, 743.0, 0.0),
    "gas4":  (1.67, 0.0, 3116.0, 0.0),
}


class Report:
    def __init__(self, name):
        self.name = name
        self.fails = 0
        self.n = 0

    def check(self, ok, msg):
        self.n += 1
        if not ok:
            self.fails += 1
        print(("PASS " if ok else "FAIL ") + msg)
        sys.stdout.flush()

    def expect_fail(self, ok, msg):
        """A deliberately wrong variant must FAIL the property (non-vacuity test)."""
        self.check(not ok, msg + " [negative control: property must NOT hold]")

    def finish(self):
        print(f"{self.name}: {self.n - self.fails}/{self.n} checks passed")
        sys.exit(1 if self.fails else 0)


# Illustrative covolumes [m^3/kg] for the Noble-Abel stiffened-gas form (eos='nasg'); gases b = 0.
COVOL = {"water": 5.0e-4}
# Cold-term coefficients (K [Pa m^6/kg^2], rho0 [kg/m^3]) of the pressure-only test EOS 'mgp'.
MGP_COLD = {"water": (2000, 700), "steam": (1000, 30)}


def _phase_eos(k, rho, e, eos, sgname=None):
    if eos == "generic":
        S = sp.Function(f"S{k + 1}")(rho, e)
        T = 1 / sp.diff(S, e)
        p = -rho**2 * sp.diff(S, rho) * T
        return p, T, S
    g, pinf, cv, qq = [sp.nsimplify(v) for v in SG_PARAMS[sgname]]
    if eos == "mgp":
        # pressure-only test EOS (Mie-Grueneisen-type cold term K (rho - rho0)^2 on water and steam): its
        # isobars are not linear cones in (alpha, m, alpha rho e); T and s are the SG placeholders.
        # Used only by t2_paths.py with closure C1, where T and s do not enter the NC products.
        K, r0 = MGP_COLD.get(sgname, (0, 0))
        K, r0 = sp.Integer(K), sp.Integer(r0)
        p = (g - 1) * rho * (e - qq) - g * pinf + K * (rho - r0)**2
        T = (p + pinf) / ((g - 1) * rho * cv)
        s = cv * sp.log((p + pinf) / rho**g)
        return p, T, s
    if eos == "nasg":
        b = sp.nsimplify(COVOL.get(sgname, 0))
        p = (g - 1) * (e - qq) / (1 / rho - b) - g * pinf
        T = (p + pinf) * (1 / rho - b) / ((g - 1) * cv)
        s = cv * sp.log((p + pinf) * (1 / rho - b)**g)
        return p, T, s
    p = (g - 1) * rho * (e - qq) - g * pinf
    T = (p + pinf) / ((g - 1) * rho * cv)
    s = cv * sp.log((p + pinf) / rho**g)
    return p, T, s


class NPhaseBN:
    """Symbolic n-phase quasi-1D BN model.

    closure: 'C1' (u_I = u_1), 'C2' (u_I = mixture velocity), 'Cgas' (u_I = mass-weighted
             velocity of phases 2..n), or one of the negative controls:
             'BAD_pliq' (u_I = u_1 but gas force p_1 d alpha_k),
             'BAD_SA'   (u_I = mixture velocity, all forces P_I d alpha_k, P_I = sum alpha_l p_l).
    wall:    'alpha' (alpha_k p_k A', correct) or 'pI' (alpha_k * P_w A' with P_w = sum alpha p)
             or 'liquid' (whole wall force on the liquid: p_1 A' on phase 1 only).
    """

    def __init__(self, n, closure="C1", eos="generic", sgnames=None, wall="alpha"):
        self.n, self.closure, self.eos, self.wall = n, closure, eos, wall
        if sgnames is None:
            sgnames = ["water", "steam", "n2", "gas4"][:n]
        self.sgnames = sgnames
        self.a_ind = list(sp.symbols(f"alpha2:{n + 1}", positive=True)) if n > 1 else []
        self.rho = list(sp.symbols(f"rho1:{n + 1}", positive=True))
        self.u = list(sp.symbols(f"u1:{n + 1}", real=True))
        self.e = list(sp.symbols(f"e1:{n + 1}", real=True))
        self.A = sp.Symbol("A", positive=True)
        self.alpha = [1 - sum(self.a_ind)] + self.a_ind
        self.W = list(self.a_ind)
        for k in range(n):
            self.W += [self.rho[k], self.u[k], self.e[k]]
        self.W.append(self.A)
        self.N = 4 * n
        self.p, self.T, self.s = [], [], []
        for k in range(n):
            p, T, s = _phase_eos(k, self.rho[k], self.e[k], eos, sgnames[k] if eos in ("sg", "nasg", "mgp") else None)
            self.p.append(p); self.T.append(T); self.s.append(s)
        self.m = [self.alpha[k] * self.rho[k] for k in range(n)]
        self.E = [self.e[k] + self.u[k]**2 / 2 for k in range(n)]
        self._closure()
        self._build()

    # index helpers
    def ia(self, l):      # column of alpha_l, l = 2..n (1-based phase index)
        return l - 2

    def iU(self, k, j):   # phase k (0-based), component j = 0 mass, 1 momentum, 2 energy
        return self.n - 1 + 3 * k + j

    @property
    def iA(self):
        return self.N - 1

    def _closure(self):
        n, m, u, p, T = self.n, self.m, self.u, self.p, self.T
        c = self.closure
        if c in ("C1", "BAD_pliq"):
            beta = [1] + [0] * (n - 1)
        elif c in ("C2", "BAD_SA"):
            M = sum(m)
            beta = [mk / M for mk in m]
        elif c == "Cgas":
            Mg = sum(m[1:])
            beta = [0] + [mk / Mg for mk in m[1:]]
        else:
            raise ValueError(c)
        self.beta = beta
        self.uI = sum(b * uk for b, uk in zip(beta, u))
        if c == "C1":
            theta = [1] + [0] * (n - 1)
        else:
            den = sum(b * Tk for b, Tk in zip(beta, T))
            theta = [b * Tk / den for b, Tk in zip(beta, T)]
        self.theta = theta
        # Pt[k][l-2], k = 0..n-1, l = 2..n
        Pt = [[None] * (n - 1) for _ in range(n)]
        for k in range(n):
            for l in range(2, n + 1):
                if c == "BAD_pliq":
                    # gas phases feel the liquid pressure, liquid balances
                    Pt[k][l - 2] = (p[0] if k + 1 == l else 0) if k > 0 else -p[0]
                elif c == "BAD_SA":
                    PI = sum(self.alpha[j] * p[j] for j in range(n))
                    # M_k = PI d alpha_k
                    Pt[k][l - 2] = PI * ((1 if k + 1 == l else 0) - (1 if k == 0 else 0))
                else:
                    d_kl = 1 if (k + 1) == l else 0
                    d_k1 = 1 if k == 0 else 0
                    Pt[k][l - 2] = p[k] * (d_kl - d_k1) - theta[k] * (p[l - 1] - p[0])
        self.Pt = Pt

    def _build(self):
        n, A = self.n, self.A
        al, rho, u, p, m, E = self.alpha, self.rho, self.u, self.p, self.m, self.E
        q = list(self.a_ind)
        f = [0] * (n - 1)
        for k in range(n):
            q += [A * m[k], A * m[k] * u[k], A * m[k] * E[k]]
            f += [A * m[k] * u[k], A * (m[k] * u[k]**2 + al[k] * p[k]),
                  A * al[k] * u[k] * (rho[k] * E[k] + p[k])]
        q.append(A)
        f.append(0)
        self.q = sp.Matrix(q)
        self.f = sp.Matrix(f)
        Wv = sp.Matrix(self.W)
        self.Q = self.q.jacobian(Wv)          # dq/dW
        self.fW = self.f.jacobian(Wv)         # df/dW
        B = sp.zeros(self.N, self.N)
        for l in range(2, n + 1):
            B[self.ia(l), self.ia(l)] = self.uI
        if self.wall == "alpha":
            wallforce = [al[k] * p[k] for k in range(n)]
        elif self.wall == "pI":
            Pw = sum(al[k] * p[k] for k in range(n))
            wallforce = [al[k] * Pw for k in range(n)]
        elif self.wall == "liquid":
            wallforce = [p[0]] + [0] * (n - 1)
        for k in range(n):
            for l in range(2, n + 1):
                B[self.iU(k, 1), self.ia(l)] = -A * self.Pt[k][l - 2]
                B[self.iU(k, 2), self.ia(l)] = -self.uI * A * self.Pt[k][l - 2]
            B[self.iU(k, 1), self.iA] = -wallforce[k]
        self.B = B
        # entropy pair (per unit length)
        self.eta = sum(A * m[k] * self.s[k] for k in range(n))
        self.Feta = sum(A * m[k] * self.s[k] * u[k] for k in range(n))

    def g(self, k):
        return self.e[k] + self.p[k] / self.rho[k] - self.T[k] * self.s[k]

    def eta_q(self):
        """Closed-form gradient of eta w.r.t. q (row vector), Lemma 9.x of T2."""
        n, A = self.n, self.A
        y = [A * (self.p[l - 1] / self.T[l - 1] - self.p[0] / self.T[0]) for l in range(2, n + 1)]
        for k in range(n):
            Tk = self.T[k]
            y += [(self.u[k]**2 / 2 - self.g(k)) / Tk, -self.u[k] / Tk, 1 / Tk]
        y.append(sum(self.alpha[k] * self.p[k] / self.T[k] for k in range(n)))
        return sp.Matrix([y])

    def mixture_rows(self):
        n = self.n
        return ([self.iU(k, 0) for k in range(n)], [self.iU(k, 1) for k in range(n)],
                [self.iU(k, 2) for k in range(n)])


def deriv_to_symbols(expr):
    """Replace Derivative(Sk(rho,e), ...) and Sk(rho,e) by plain symbols (for simplification)."""
    reps = {}
    for d in sorted(expr.atoms(sp.Derivative), key=lambda d: -sum(c for _, c in d.variable_count)):
        name = "D_" + str(d.expr.func) + "_" + "".join(f"{v}{c}" for v, c in d.variable_count)
        reps[d] = sp.Symbol(name)
    expr = expr.xreplace(reps)
    freps = {f: sp.Symbol(str(f.func) + "v") for f in expr.atoms(sp.Function)
             if str(f.func).startswith("S")}
    return expr.xreplace(freps)


def is_zero(expr):
    expr = deriv_to_symbols(sp.sympify(expr))
    num, _ = sp.fraction(sp.together(expr))
    return sp.expand(num) == 0


# ---------------------------------------------------------------- numerics (mpmath)

class Numeric:
    """mpmath evaluation of the quasilinear matrix J(q) = df/dq + B(q) for an 'sg' model."""

    def __init__(self, model, extra=None):
        assert model.eos in ("sg", "nasg", "mgp")
        self.M = model
        W = model.W
        self._Q = sp.lambdify(W, model.Q, "mpmath")
        self._fW = sp.lambdify(W, model.fW, "mpmath")
        self._B = sp.lambdify(W, model.B, "mpmath")
        self._uI = sp.lambdify(W, model.uI, "mpmath")
        self._c = [sp.lambdify(W, sp.sqrt(sp.diff(model.p[k], model.rho[k])
                                          + model.p[k] / model.rho[k]**2 * sp.diff(model.p[k], model.e[k])),
                               "mpmath") for k in range(model.n)]
        self._p = [sp.lambdify(W, model.p[k], "mpmath") for k in range(model.n)]
        self.extra = {}
        for name, ex in (extra or {}).items():
            self.extra[name] = (sp.lambdify(W, ex, "mpmath"),
                                sp.lambdify(W, sp.Matrix([ex]).jacobian(sp.Matrix(W)), "mpmath"))

    def J(self, Wv):
        Q = mp.matrix(self._Q(*Wv))
        return mp.matrix(self._fW(*Wv)) * mp.inverse(Q) + mp.matrix(self._B(*Wv))

    def Q(self, Wv):
        return mp.matrix(self._Q(*Wv))

    def uI(self, Wv):
        return self._uI(*Wv)

    def c(self, k, Wv):
        return self._c[k](*Wv)

    def pk(self, k, Wv):
        return self._p[k](*Wv)

    def grad_q(self, name, Wv):
        """gradient (row) of an extra function w.r.t. q."""
        _, gW = self.extra[name]
        return mp.matrix(gW(*Wv)) * mp.inverse(self.Q(Wv))

    def theory_eigs(self, Wv):
        n = self.M.n
        u = [Wv[n - 1 + 3 * k + 1] for k in range(n)]
        ev = [mp.mpf(0)] + [self.uI(Wv)] * (n - 1)
        for k in range(n):
            ck = self.c(k, Wv)
            ev += [u[k] - ck, u[k], u[k] + ck]
        return sorted(ev)


def nullspace(Mx, tol):
    """Right null space of an mpmath matrix via SVD; returns list of column vectors and sing. values."""
    U, S, V = mp.svd_r(Mx)
    N = Mx.cols
    sv = [S[i] for i in range(len(S))]
    null = [mp.matrix([V[i, j] for j in range(N)]) for i in range(N) if (i >= len(sv) or sv[i] < tol)]
    return null, sv


def sg_state(model, alphas, rhos, us, ps, A=1):
    """Primitive W from (alpha_2..n, rho_k, u_k, p_k, A) for an SG model."""
    W = [mp.mpf(a) for a in alphas]
    for k in range(model.n):
        g, pinf, cv, qq = [mp.mpf(str(v)) for v in SG_PARAMS[model.sgnames[k]]]
        e = (mp.mpf(ps[k]) + g * pinf) / ((g - 1) * mp.mpf(rhos[k])) + qq
        W += [mp.mpf(rhos[k]), mp.mpf(us[k]), e]
    W.append(mp.mpf(A))
    return W
