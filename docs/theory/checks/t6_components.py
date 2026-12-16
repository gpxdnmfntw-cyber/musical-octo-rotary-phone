"""T6 checks: pumps and valves as junction components (Section 8 of the chapter).

Pump: homologous four-quadrant curves in Chebyshev form.  a = omega/omega_R, v = Q/Q_R, r^2 = a^2+v^2,
(c, s) = (a, v)/r = (cos th, sin th):   h/r^2 = W_H(th),  beta/r^2 = W_B(th),
   W(th) = E(c) + s O(c),   E = sum e_n T_n(c),  O = sum o_n U_{n-1}(c)   (cos n th = T_n(c), sin n th = s U_{n-1}(c)).
 P1  the (T_n, s U_{n-1}) form is the Fourier series of W; U_{n-1} = T_n'/n
 P2  a homogeneous-quadratic model with sign-correct losses is reproduced; coefficient decay n^-3 (|v|v terms)
 P3  second-law admissibility  W_B cos th - eta_R W_H sin th >= 0  for all th (dissipation >= 0 in all quadrants);
     a smooth polynomial model without |.| violates it in reverse flow; truncated series checked
 V1  valve as contraction + Borda-Carnot expansion: K(phi) = (1/phi-1)^2; the product form of the loss relation
     is regular at phi=0 (closed) and phi=1 (open)
 V2  choked valve: mass flow capped by the sonic throat flux through max(p_down, p_crit) (no switching parameter)
 V3  closed valve: the product-form row has zero gradient at phi = 0; exact closed row mdot = 0; conditioning for phi -> 0
"""
import numpy as np
from numpy.polynomial import chebyshev as Cb
from t6_common import check, finish

# ---------------------------------------------------------------- P1
th = np.linspace(-np.pi, np.pi, 41)
c, s = np.cos(th), np.sin(th)
err = 0.0
for n in range(1, 9):
    e = np.zeros(n + 1)
    e[n] = 1
    Tn = Cb.chebval(c, e)
    Un1 = Cb.chebval(c, Cb.chebder(e)) / n
    err = max(err, np.max(np.abs(Tn - np.cos(n * th))), np.max(np.abs(s * Un1 - np.sin(n * th))))
check("P1 cos(n th) = T_n(c), sin(n th) = s T_n'(c)/n for n <= 8", err < 1e-12, "max err %.1e" % err)

# ---------------------------------------------------------------- P2, P3
b, kf, kd = 0.35, 0.35, 0.12
Nh, Nb = 1 + b - kf, 1 + b + kd
eta_R = Nh / Nb


def model(a, v, smooth=False):
    if smooth:
        return (a * a + b * a * v - kf * v * v) / Nh, (a * v + b * v * v + kd * a * a) / Nb
    return (a * a + b * a * v - kf * v * np.abs(v)) / Nh, (a * v + b * v * v + kd * a * np.abs(a)) / Nb


def fit(fun, M):
    """Chebyshev coefficients e_n (n=0..M) of E and o_n (n=1..M-1) of O from the CGL nodes c_j = cos(pi j/M)"""
    tj = np.pi * np.arange(M + 1) / M
    cj, sj = np.cos(tj), np.sin(tj)
    Wp, Wm = fun(cj, sj), fun(cj, -sj)                  # upper / lower half of the (a,v) circle
    E = 0.5 * (Wp + Wm)
    e = np.linalg.solve(Cb.chebvander(cj, M), E)        # DCT-I
    Oin = 0.5 * (Wp[1:-1] - Wm[1:-1])                   # = sin(th_j) O(c_j) at interior nodes
    n = np.arange(1, M)
    o = np.linalg.solve(np.sin(np.outer(tj[1:-1], n)), Oin)   # DST-I
    return e, o


def evalW(e, o, a, v):
    r = np.hypot(a, v)
    cc, ss = a / r, v / r
    O = sum(o[n - 1] * Cb.chebval(cc, Cb.chebder(np.eye(n + 1)[n])) / n for n in range(1, len(o) + 1))
    return r * r * (Cb.chebval(cc, e) + ss * O)


rng = np.random.default_rng(3)
pts = rng.uniform(-1.5, 1.5, (400, 2))
wh = lambda cj, sj: model(cj, sj)[0]
wb = lambda cj, sj: model(cj, sj)[1]
errs = []
for M in (8, 16, 32, 64):
    eh, oh = fit(wh, M)
    eb, ob = fit(wb, M)
    errs.append(max(np.max(np.abs(evalW(eh, oh, pts[:, 0], pts[:, 1]) - model(pts[:, 0], pts[:, 1])[0])),
                    np.max(np.abs(evalW(eb, ob, pts[:, 0], pts[:, 1]) - model(pts[:, 0], pts[:, 1])[1]))))
rate = np.log2(errs[1] / errs[3]) / 2
check("P2 four-quadrant model reproduced by the Chebyshev form; algebraic convergence (|v|v, |a|a kinks)",
      errs[-1] < 2e-4 and 1.6 < rate < 3.4, "max err M=8,16,32,64: " + ", ".join("%.1e" % e for e in errs) + "; rate %.2f" % rate)
ehs, ohs = fit(lambda cj, sj: model(cj, sj, True)[0], 4)
es = np.max(np.abs(evalW(ehs, ohs, pts[:, 0], pts[:, 1]) - model(pts[:, 0], pts[:, 1], True)[0]))
check("P2 a smooth homogeneous-quadratic curve is represented exactly with degree 2", es < 1e-13 and np.max(np.abs(ehs[3:])) < 1e-14, "max err %.1e" % es)

tt = np.linspace(-np.pi, np.pi, 2001)
ca, sa = np.cos(tt), np.sin(tt)
D = lambda smooth: model(ca, sa, smooth)[1] * ca - eta_R * model(ca, sa, smooth)[0] * sa
check("P3 sign-correct model: dissipation function W_B cos th - eta_R W_H sin th >= 0 on the whole circle; rated efficiency < 1",
      D(False).min() > -1e-15 and eta_R < 1, "min %.1e, eta_R = %.3f" % (D(False).min(), eta_R))
check("P3 smooth polynomial model (no |.|): second law violated in reverse flow", D(True).min() < -0.05, "min %.3f at th = %.2f rad" % (D(True).min(), tt[np.argmin(D(True))]))
defs = []
for M in (8, 32):
    eh, oh = fit(wh, M)
    eb, ob = fit(wb, M)
    Dt = evalW(eb, ob, ca, sa) * ca - eta_R * evalW(eh, oh, ca, sa) * sa
    defs.append(Dt.min())
check("P3 truncated series (M=8, 32) stay admissible here: min of the dissipation function within the truncation error of the exact min",
      min(defs) > 0 and abs(defs[0] - D(False).min()) < 2e-2 and abs(defs[1] - D(False).min()) < 2e-3,
      "min dissipation function: M=8: %.4f, M=32: %.4f, exact %.4f" % (defs[0], defs[1], D(False).min()))

# ---------------------------------------------------------------- V1
import sympy as sp
phi, rho, u, dp0, mdot, Ap = sp.symbols("phi rho u Delta_p0 mdot A_p", positive=True)
ut = u / phi                                             # throat velocity (pipe velocity u), incompressible
K = sp.simplify((ut - u) ** 2 / u ** 2)                  # Borda-Carnot: dp0 = rho (u_t-u)^2/2
check("V1 valve = isentropic contraction + Borda-Carnot expansion: K(phi) = (1/phi-1)^2", sp.simplify(K - (1 / phi - 1) ** 2) == 0)
Rv = (1 - phi) ** 2 * mdot ** 2 - 2 * rho * phi ** 2 * Ap ** 2 * dp0   # product form of dp0 = K rho u^2/2, u = mdot/(rho A_p)
check("V1 product form (1-phi)^2 mdot|mdot| = 2 rho phi^2 A_p^2 dp0 is polynomial in phi: closed valve -> mdot=0, open -> dp0=0",
      sp.simplify(Rv.subs(phi, 0) - mdot ** 2) == 0 and sp.simplify(Rv.subs(phi, 1) + 2 * rho * Ap ** 2 * dp0) == 0)

# ---------------------------------------------------------------- V2
g = 1.4


def throat_flux(p0u, rho0u, pd):
    pc = p0u * (2 / (g + 1)) ** (g / (g - 1))
    pt = np.maximum(pd, pc)                               # sonic cap: characteristic condition, not a tuned switch
    x = pt / p0u
    return np.sqrt(2 * g / (g - 1) * p0u * rho0u * (x ** (2 / g) - x ** ((g + 1) / g)))


pd = np.linspace(1.0, 0.0, 2001)
G = throat_flux(1.0, 1.0, pd)
pc = (2 / (g + 1)) ** (g / (g - 1))
check("V2 throat mass flux: continuous, non-decreasing as p_down falls, constant below p_crit, C^1 at p_crit",
      np.all(np.diff(G) > -1e-15) and np.ptp(G[pd < pc]) < 1e-15 and G[0] == 0.0
      and abs((throat_flux(1, 1, pc + 1e-6) - throat_flux(1, 1, pc)) / 1e-6) < 1e-4,
      "G_crit = %.4f sqrt(p0 rho0), p_crit/p0 = %.4f" % (G[-1], pc))
# ---------------------------------------------------------------- V3
# Toy two-port: unknowns x = (mdot, p_a, p_b); rows: the two characteristic relations of the adjacent pipes
# (impedance Z, pipe pressures P_a, P_b) and the valve row.  rho = A_p = Z = 1.
Zi, Pa, Pb = 1.0, 1.1, 1.0


def valve_jac(ph, md, form):
    """Jacobian of (C_a, C_b, valve row) with respect to (mdot, p_a, p_b)"""
    if form == "product":                                # (1-phi)^2 mdot|mdot| - 2 phi^2 (p_a - p_b)
        row = [2 * (1 - ph) ** 2 * abs(md), -2 * ph ** 2, 2 * ph ** 2]
    elif form == "K":                                    # K(phi) mdot|mdot| - 2 (p_a - p_b), phi > 0
        row = [2 * (1 / ph - 1) ** 2 * abs(md), -2.0, 2.0]
    else:                                                # exact closed row: mdot = 0
        row = [1.0, 0.0, 0.0]
    return np.array([[Zi, 1.0, 0.0], [-Zi, 0.0, 1.0], row])


def valve_mdot(ph):
    """solution of the toy problem for P_a > P_b: (1-phi)^2 m^2 + 4 phi^2 Z m - 2 phi^2 (P_a - P_b) = 0, m >= 0"""
    a, b, c = (1 - ph) ** 2, 4 * ph ** 2 * Zi, 2 * ph ** 2 * (Pa - Pb)
    return 2 * c / (b + np.sqrt(b * b + 4 * a * c))


sv_prod = np.linalg.svd(valve_jac(0.0, 0.0, "product"), compute_uv=False)
sv_closed = np.linalg.svd(valve_jac(0.0, 0.0, "closed"), compute_uv=False)
check("V3 closed valve (phi = 0, mdot = 0): the product-form row has zero gradient (rank 2 of 3); the exact row mdot = 0 is regular",
      sv_prod[-1] == 0.0 and np.linalg.matrix_rank(valve_jac(0.0, 0.0, "product")) == 2 and sv_closed[-1] > 0.3,
      "singular values: product form %s; closed row %s" % (np.array2string(sv_prod, precision=3), np.array2string(sv_closed, precision=3)))
phs = 10.0 ** -np.arange(1, 7)
md = np.array([valve_mdot(p_) for p_ in phs])
check("V3 the solution tends to the closed state linearly in phi: mdot/phi -> A_p sqrt(2 rho dP) (the closed row is the limit, no threshold)",
      abs(md[-1] / phs[-1] / np.sqrt(2 * (Pa - Pb)) - 1) < 1e-5 and np.all(np.diff(md) < 0), "mdot/phi = " + ", ".join("%.5f" % q for q in md / phs))
cond = {f: np.array([np.linalg.cond(valve_jac(p_, m_, f)) for p_, m_ in zip(phs, md)]) for f in ("product", "K")}
cond0 = np.array([np.linalg.cond(valve_jac(p_, 0.0, "product")) for p_ in phs])      # at the no-flow state of an almost closed valve
Jn = [valve_jac(p_, m_, "product") for p_, m_ in zip(phs, md)]
condn = np.array([np.linalg.cond(J / np.linalg.norm(J, axis=1)[:, None]) for J in Jn])
slope = lambda c: np.polyfit(np.log(phs), np.log(c), 1)[0]
check("V3 conditioning for phi -> 0: product form ~ phi^-1 at the flowing solution and ~ phi^-2 at mdot = 0; K form ~ phi^-1; row-normalised Jacobian bounded",
      abs(slope(cond["product"]) + 1) < 0.05 and abs(slope(cond0) + 2) < 0.05 and abs(slope(cond["K"]) + 1) < 0.05 and condn.max() < 10 and abs(condn[-1] - condn[-2]) < 1e-3,
      "slopes d ln cond / d ln phi: product %.2f (solution), %.2f (mdot=0); K form %.2f; row-normalised cond <= %.2f" % (slope(cond["product"]), slope(cond0), slope(cond["K"]), condn.max()))
finish()
