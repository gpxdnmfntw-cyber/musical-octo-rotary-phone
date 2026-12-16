"""T2 checks: choice of the DLM path for path-conservative fluctuations (T2 Section 9.10).

Path candidates between states L and R:
  'prim': linear in w = (alpha_l, rho_k, u_k, p_k, A)
  'cons': linear in q (conservative variables)
Generalised jump relation of a discontinuity with speed sigma along path Psi:
  sigma (q_R - q_L) = f(q_R) - f(q_L) + int_0^1 B(Psi) Psi' dtau.

Claims checked:
  Prop 9.2  C1: the NC integrand B(Psi)Psi' along the primitive path is a polynomial in tau of degree <= 3
            (<= 2 if A_L = A_R) and needs no EOS evaluation; C2: not polynomial (rational, needs T(rho,p)).
  Prop 9.3  primitive path: exact jump relations for (a) rest states with arbitrary jumps of alpha, rho, A
            and uniform p; (b) moving contacts with uniform u and p; (b') zero-slip u_I-contacts with
            gas-liquid pressure disequilibrium.  The conservative path violates (a) (A jump) and, for EOS
            whose isobars are not linear cones in (alpha, m, alpha rho e) (test EOS 'mgp'), (b) and (b').
  Prop 9.4  u_I-contact with slip (exact Riemann-invariant states, C1): jump-relation defect of the
            primitive path is O(|Delta alpha|^3).
"""
import random
import sympy as sp
import mpmath as mp
from t2_model import NPhaseBN, Numeric, Report, SG_PARAMS, COVOL, MGP_COLD

mp.mp.dps = 50
R = Report("t2_paths")
random.seed(17)
tau = sp.Symbol("tau")


def sgp(name):
    return [mp.mpf(str(v)) for v in SG_PARAMS[name]]


def e_of(name, rho, p, eos="sg"):
    g, pinf, cv, q = sgp(name)
    b = mp.mpf(str(COVOL.get(name, 0))) if eos == "nasg" else 0
    if eos == "mgp" and name in MGP_COLD:
        K, r0 = MGP_COLD[name]
        p = p - K * (rho - r0)**2
    return (p + g * pinf) * (1 / rho - b) / (g - 1) + q


# ---------------------------------------------------------------- Prop 9.2: polynomial structure
for clo, expect_poly in [("C1", True), ("C2", False)]:
    for n in (2, 3):
        M = NPhaseBN(n, clo, eos="sg")
        # primitive path with random rational end states; e = e(rho, p) (stiffened gas, exact rationals)
        subs = {}
        rnd = lambda a, b: sp.Rational(random.randint(a, b), 7)
        for l in M.a_ind:
            subs[l] = rnd(1, 3) / 10 + tau * rnd(-1, 1) / 10
        for k in range(n):
            g, pinf, cv, q = [sp.nsimplify(v) for v in SG_PARAMS[M.sgnames[k]]]
            rho = rnd(100, 200) + tau * rnd(-50, 50)
            p = rnd(10**6, 2 * 10**6) + tau * rnd(-10**5, 10**5)
            subs[M.rho[k]] = rho
            subs[M.u[k]] = rnd(-30, 30) + tau * rnd(-30, 30)
            subs[M.e[k]] = (p + g * pinf) / ((g - 1) * rho) + q
        for dA_zero in (False, True):
            subs[M.A] = rnd(5, 9) + (0 if dA_zero else tau * rnd(1, 3))
            Wt = sp.Matrix([sp.sympify(w).subs(subs) for w in M.W])
            qt = M.q.subs(subs)
            dq = qt.diff(tau)
            integrand = (M.B.subs(subs) * dq).applyfunc(lambda x: sp.cancel(sp.together(x)))
            polys = [sp.Poly(x, tau) if x.is_polynomial(tau) else None for x in integrand]
            is_poly = all(p_ is not None for p_ in polys)
            deg = max((p_.degree() for p_ in polys if p_ is not None and not p_.is_zero), default=0)
            if expect_poly:
                lim = 2 if dA_zero else 3
                R.check(is_poly and deg <= lim,
                        f"n={n} C1, {'A_L=A_R' if dA_zero else 'A jump'}: NC integrand polynomial in tau, degree {deg} <= {lim}")
            else:
                R.expect_fail(is_poly, f"n={n} C2, {'A_L=A_R' if dA_zero else 'A jump'}: NC integrand polynomial in tau")


# ---------------------------------------------------------------- numerics: jump relations
class Jump:
    def __init__(self, n, clo, eos="sg"):
        self.eos = eos
        self.M = NPhaseBN(n, clo, eos=eos)
        self.num = Numeric(self.M)
        W = self.M.W
        self._q = sp.lambdify(W, self.M.q, "mpmath")
        self._f = sp.lambdify(W, self.M.f, "mpmath")

    def W_from_prim(self, alphas, rhos, us, ps, A):
        M = self.M
        Wv = [mp.mpf(a) for a in alphas]
        for k in range(M.n):
            Wv += [mp.mpf(rhos[k]), mp.mpf(us[k]), e_of(M.sgnames[k], mp.mpf(rhos[k]), mp.mpf(ps[k]), self.eos)]
        Wv.append(mp.mpf(A))
        return Wv

    def W_from_q(self, qv):
        qv = [qv[i] for i in range(self.M.N)]
        n = self.M.n
        A = qv[-1]
        al = [1 - sum(qv[:n - 1])] + list(qv[:n - 1])
        Wv = list(qv[:n - 1])
        for k in range(n):
            U0, U1, U2 = qv[n - 1 + 3 * k: n - 1 + 3 * k + 3]
            u = U1 / U0
            Wv += [U0 / (A * al[k]), u, U2 / U0 - u**2 / 2]
        Wv.append(A)
        return Wv

    def q(self, Wv):
        return mp.matrix(self._q(*Wv))

    def residual(self, PL, PR, sigma, path):
        """PL, PR = (alphas, rhos, us, ps, A) primitive tuples."""
        WL, WR = self.W_from_prim(*PL), self.W_from_prim(*PR)
        qL, qR = self.q(WL), self.q(WR)
        n = self.M.n

        lin = lambda a, b, t: mp.mpf(a) + t * (mp.mpf(b) - mp.mpf(a))

        def prim_at(t):
            al = [lin(a, b, t) for a, b in zip(PL[0], PR[0])]
            rh = [lin(a, b, t) for a, b in zip(PL[1], PR[1])]
            uu = [lin(a, b, t) for a, b in zip(PL[2], PR[2])]
            pp = [lin(a, b, t) for a, b in zip(PL[3], PR[3])]
            return self.W_from_prim(al, rh, uu, pp, lin(PL[4], PR[4], t))

        def integrand(t, i):
            if path == "prim":
                Wt = prim_at(t)
                # B has non-zero columns only for alpha_l and A, whose path derivatives are exact constants
                dq = mp.zeros(self.M.N, 1)
                for c in range(n - 1):
                    dq[c] = mp.mpf(PR[0][c]) - mp.mpf(PL[0][c])
                dq[self.M.N - 1] = mp.mpf(PR[4]) - mp.mpf(PL[4])
            else:
                qt = qL + t * (qR - qL)
                Wt = self.W_from_q(qt)
                dq = qR - qL
            Bm = mp.matrix(self.num._B(*Wt))
            return (Bm * dq)[i]

        N = self.M.N
        nc = mp.matrix([mp.quad(lambda t: integrand(t, i), [0, 1]) for i in range(N)])
        fL, fR = mp.matrix(self._f(*WL)), mp.matrix(self._f(*WR))
        r = (fR - fL) + nc - sigma * (qR - qL)
        scale = mp.norm(fR - fL) + mp.norm(sigma * (qR - qL)) + mp.norm(nc)
        return mp.norm(r) / scale


for n, eos in ((2, "sg"), (2, "nasg"), (2, "mgp"), (3, "mgp")):
    J = Jump(n, "C1", eos)
    # (a) rest state, uniform p, jumps in alpha, rho, A
    P = mp.mpf("7.3e6")
    PL = ([0.01] + [0.02] * (n - 2), [740, 40] + [30] * (n - 2), [0] * n, [P] * n, 1.0)
    PR = ([0.85] + [0.05] * (n - 2), [700, 20] + [55] * (n - 2), [0] * n, [P] * n, 1.7)
    rp, rc = J.residual(PL, PR, 0, "prim"), J.residual(PL, PR, 0, "cons")
    R.check(rp < mp.mpf("1e-30"), f"n={n} C1 {eos} rest state with alpha/rho/A jumps: primitive path exact (rel {mp.nstr(rp, 3)})")
    R.expect_fail(rc < mp.mpf("1e-30"), f"n={n} C1 {eos} rest state: conservative path exact (rel {mp.nstr(rc, 3)})")
    # (b) moving contact, uniform u and p, A const
    u0 = mp.mpf("3.5")
    PL = ([0.05] + [0.02] * (n - 2), [740, 40] + [30] * (n - 2), [u0] * n, [P] * n, 1.0)
    PR = ([0.70] + [0.15] * (n - 2), [720, 25] + [50] * (n - 2), [u0] * n, [P] * n, 1.0)
    rp, rc = J.residual(PL, PR, u0, "prim"), J.residual(PL, PR, u0, "cons")
    R.check(rp < mp.mpf("1e-30"), f"n={n} C1 {eos} moving contact, uniform u,p: primitive path exact (rel {mp.nstr(rp, 3)})")
    if eos in ("sg", "nasg"):
        print(f"INFO n={n} {eos} moving contact: conservative path rel defect {mp.nstr(rc, 3)} "
              "(exact for EOS whose isobars are linear cones in (alpha, m, alpha rho e), A const)")
    else:
        R.expect_fail(rc < mp.mpf("1e-30"), f"n={n} C1 {eos} moving contact: conservative path exact (rel {mp.nstr(rc, 3)})")

# (b') zero-slip u_I-contact with gas-liquid pressure disequilibrium (exact states: u_k = u_1,
#      gas p_k invariant, sum alpha_k p_k invariant), non-cone EOS
for n in (2, 3):
    J = Jump(n, "C1", "mgp")
    u0 = mp.mpf("2.5"); pg = mp.mpf("6.8e6"); p1L = mp.mpf("7.4e6")
    aL = [mp.mpf("0.10")] + [mp.mpf("0.05")] * (n - 2)
    aR = [mp.mpf("0.55")] + [mp.mpf("0.20")] * (n - 2)
    a1L, a1R = 1 - sum(aL), 1 - sum(aR)
    p1R = (a1L * p1L + pg * (sum(aL) - sum(aR))) / a1R
    PL = (aL, [740, 40] + [30] * (n - 2), [u0] * n, [p1L] + [pg] * (n - 1), 1.0)
    PR = (aR, [730, 22] + [45] * (n - 2), [u0] * n, [p1R] + [pg] * (n - 1), 1.0)
    rp, rc = J.residual(PL, PR, u0, "prim"), J.residual(PL, PR, u0, "cons")
    R.check(rp < mp.mpf("1e-30"), f"n={n} C1 mgp zero-slip contact, p_1 != p_g: primitive path exact (rel {mp.nstr(rp, 3)})")
    R.expect_fail(rc < mp.mpf("1e-30"), f"n={n} C1 mgp zero-slip contact, p_1 != p_g: conservative path exact (rel {mp.nstr(rc, 3)})")

# (c) u_I-contact with slip, n = 2, C1: exact states from Riemann invariants of Prop 5.5
J = Jump(2, "C1")
g2, pinf2, cv2, q2 = sgp("steam")
aL, r1, u1, p1L, r2L, u2L, p2L = [mp.mpf(x) for x in ("0.3", "740", "2", "7e6", "40", "60", "7.1e6")]
m2L = aL * r2L
jflux = m2L * (u2L - u1)
Kis = (p2L + pinf2) / r2L**g2


def h2(r):
    p = Kis * r**g2 - pinf2
    return e_of("steam", r, p) + p / r


Hrel = h2(r2L) + (u2L - u1)**2 / 2
mom = (1 - aL) * p1L + aL * p2L + jflux * (u2L - u1)
defects = []
for dal in [mp.mpf(1) / 10 / 2**i for i in range(7)]:
    aR = aL + dal
    r2R = mp.findroot(lambda r: h2(r) + (jflux / (aR * r))**2 / 2 - Hrel, r2L)
    p2R = Kis * r2R**g2 - pinf2
    u2R = u1 + jflux / (aR * r2R)
    p1R = (mom - aR * p2R - jflux * (u2R - u1)) / (1 - aR)
    PL = ([aL], [r1, r2L], [u1, u2L], [p1L, p2L], 1)
    PR = ([aR], [r1, r2R], [u1, u2R], [p1R, p2R], 1)
    defects.append((dal, J.residual(PL, PR, u1, "prim"), J.residual(PL, PR, u1, "cons")))
sp_ = mp.log(defects[-2][1] / defects[-1][1]) / mp.log(defects[-2][0] / defects[-1][0])
sc_ = mp.log(defects[-2][2] / defects[-1][2]) / mp.log(defects[-2][0] / defects[-1][0])
print("INFO slip contact (d alpha, rel defect prim, rel defect cons): " +
      "; ".join(f"({mp.nstr(a, 3)}, {mp.nstr(b, 3)}, {mp.nstr(c, 3)})" for a, b, c in defects))
# relative defect = absolute defect / O(d alpha) scale  ->  slope 2 relative = 3 absolute
R.check(abs(sp_ - 2) < 0.1, f"slip u_I-contact: primitive-path jump defect O(dalpha^3) (relative slope {mp.nstr(sp_, 3)} ~ 2)")
print(f"INFO conservative-path relative slope {mp.nstr(sc_, 3)}")

R.finish()
