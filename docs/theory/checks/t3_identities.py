"""T3 check: thermodynamic identities used by the surrogates (SymPy, exact).

All identities of T3 sections 3-5 are identities between the 2-jets (values of
the derivatives up to order two at one point) of a fundamental relation.  They
are verified on generic bivariate cubic polynomials (arbitrary 3-jets) in exact
rational arithmetic: the thermodynamic variables stay symbolic, the jet
coefficients are drawn at random three times (see ``zero``).  Closed-form
equations of state (ideal gas, van der Waals) are checked fully symbolically.
"""
import random

import sympy as sp

import t3_common as tc

chk = tc.Check("t3_identities")


_COEF = []
_RNG = random.Random(20260)


def zero(expr):
    """Exact identity test.

    Coefficient symbols of the generic jets are replaced by random rationals
    (three independent draws); the remaining expression is a rational function
    of the thermodynamic variables with rational coefficients and must cancel
    to 0 identically.  (Exact arithmetic; by the Schwartz-Zippel lemma a
    non-identity survives a draw with negligible probability.)
    """
    expr = sp.sympify(expr).doit()
    for _ in range(3):
        sub = {c: sp.Rational(_RNG.randint(-9, 9) or 1, _RNG.randint(1, 9)) for c in _COEF}
        if sp.cancel(sp.together(expr.subs(sub))) != 0:
            return False
    return True


def generic(name, x, y, deg=3):
    """Polynomial in (x, y) with independent symbolic coefficients (generic jet)."""
    out = 0
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            c = sp.Symbol(f"{name}{i}{j}")
            _COEF.append(c)
            out += c * x ** i * y ** j
    return out


v, e, rho, T, p_ = sp.symbols("v e rho T p", positive=True)

# ---------------------------------------------------------------------------
# (A) entropy as fundamental relation, natural variables (v, e)
# ---------------------------------------------------------------------------
S = generic("a", v, e)                       # s~(v, e)
Sv, Se = sp.diff(S, v), sp.diff(S, e)
Svv, Sve, See = sp.diff(S, v, 2), sp.diff(S, v, e), sp.diff(S, e, 2)
TA = 1 / Se
pA = Sv / Se
# sound speed from its definition c^2 = -v^2 (dp/dv)_s, (d/dv)_s = d_v - p d_e
c2_def = -v ** 2 * (sp.diff(pA, v) - pA * sp.diff(pA, e))
c2_A = -v ** 2 * TA * (Svv - 2 * pA * Sve + pA ** 2 * See)
chk.ok(zero(c2_def - c2_A),
       "P3.2  c^2 = -v^2 T (s_vv - 2 p s_ve + p^2 s_ee)  [quadratic form of the Hessian along (1,-p)]")

# same in (rho, e):  s(rho, e) = s~(1/rho, e)
s_re = S.subs(v, 1 / rho)
sr, se = sp.diff(s_re, rho), sp.diff(s_re, e)
srr, sre, see = sp.diff(s_re, rho, 2), sp.diff(s_re, rho, e), sp.diff(s_re, e, 2)
p_re = -rho ** 2 * sr / se
chk.ok(zero(p_re - pA.subs(v, 1 / rho)), "D3.1  p = -rho^2 s_rho / s_e")
c2_re = 2 * p_re / rho - rho ** 2 / se ** 3 * (se ** 2 * srr - 2 * se * sr * sre + sr ** 2 * see)
chk.ok(zero(c2_re - c2_A.subs(v, 1 / rho)),
       "P3.2  c^2 = 2p/rho - (rho^2/s_e^3)(s_e^2 s_rr - 2 s_e s_r s_re + s_r^2 s_ee)")
# equivalently c^2 = p_rho|e + (p/rho^2) p_e|rho
chk.ok(zero(sp.diff(p_re, rho) + p_re / rho ** 2 * sp.diff(p_re, e) - c2_re),
       "P3.2  c^2 = (dp/drho)_e + (p/rho^2)(dp/de)_rho")
# c_v, Grueneisen, Jacobian entries
cvA = -Se ** 2 / See
chk.ok(zero(1 / sp.diff(TA, e) - cvA), "D3.1  c_v = -s_e^2 / s_ee = 1/(dT/de)_v")
Gam = v * sp.diff(pA, e)
chk.ok(zero(Gam - v * TA * (Sve - pA * See)), "D3.1  Gamma = v (dp/de)_v = v T (s_ve - p s_ee)")
gA = e + pA * v - TA * S
chk.ok(zero(sp.diff(gA, e) - (v * sp.diff(pA, e) - S * sp.diff(TA, e)))
       and zero(sp.diff(gA, v) - (v * sp.diff(pA, v) - S * sp.diff(TA, v))),
       "P3.4  dg = v dp - s dT holds identically for (T, p, g) derived from any s(v, e)")

# Hessians in other variables (P3.3): which function must be concave
m_ = sp.Symbol("m", positive=True)                      # m = rho e
Hve = sp.Matrix([[Svv, Sve], [Sve, See]])
Scons = rho * S.subs({v: 1 / rho, e: m_ / rho}, simultaneous=True)   # rho s as function of (rho, m)
Hcons = sp.hessian(Scons, (rho, m_))
Bm = sp.Matrix([[-v, 0], [-e, 1]])
rhs = (Bm.T * Hve * Bm / rho).subs({v: 1 / rho, e: m_ / rho}, simultaneous=True)
chk.ok(all(zero(Hcons[i, j] - rhs[i, j]) for i in range(2) for j in range(2)),
       "P3.3  Hess_(rho, rho e)(rho s) = (1/rho) B^T Hess_(v,e)(s) B,  B = [[-v,0],[-e,1]]  (congruence)")
Hre = sp.Matrix([[srr, sre], [sre, see]])
Cm = sp.diag(-1 / rho ** 2, 1)
rhs2 = (Cm.T * Hve * Cm).subs(v, 1 / rho) + sp.diag(2 * Sv.subs(v, 1 / rho) / rho ** 3, 0)
chk.ok(all(zero(Hre[i, j] - rhs2[i, j]) for i in range(2) for j in range(2)),
       "P3.3  Hess_(rho,e)(s) = C^T Hess_(v,e)(s) C + diag(2 v^3 p/T, 0): NOT a congruence")

# first-order sensitivity of c^2 (P7.1)
dSv, dSe, dSvv, dSve, dSee, eps = sp.symbols("dSv dSe dSvv dSve dSee epsilon")
jet = sp.symbols("j_v j_e j_vv j_ve j_ee")


def c2_of(jv, je, jvv, jve, jee):
    pp = jv / je
    return -v ** 2 / je * (jvv - 2 * pp * jve + pp ** 2 * jee)


c2j = c2_of(*jet)
pert = [dSv, dSe, dSvv, dSve, dSee]
dc2 = sum(sp.diff(c2j, j) * d for j, d in zip(jet, pert))
Tj = 1 / jet[1]
pj = jet[0] / jet[1]
dT = -Tj ** 2 * dSe
dp = Tj * dSv - pj * Tj * dSe
Gj = v * Tj * (jet[3] - pj * jet[4])
dc2_formula = (-v ** 2 * Tj * (dSvv - 2 * pj * dSve + pj ** 2 * dSee)
               + c2j * dT / Tj + 2 * v * Gj * dp)
chk.ok(zero(dc2 - dc2_formula),
       "P7.1  delta c^2 = -v^2 T w^T dH w + c^2 dT/T + 2 v Gamma dp,  w = (1, -p)")

# ---------------------------------------------------------------------------
# (B) Helmholtz f(v, T) / f(rho, T) and equivalence with (A)
# ---------------------------------------------------------------------------
F = generic("b", v, T)
pB = -sp.diff(F, v)
sB = -sp.diff(F, T)
eB = F - T * sp.diff(F, T)
cvB = -T * sp.diff(F, T, 2)
chk.ok(zero(sp.diff(eB, T) - cvB), "D4.1  (de/dT)_v = c_v = -T f_TT  (slope of the inner Newton equation)")

# Hessian of s~(v, e) expressed through f(v, T): chain rule with J = d(v,e)/d(v,T)
J = sp.Matrix([[1, 0], [sp.diff(eB, v), sp.diff(eB, T)]])
Jinv = sp.Matrix([[1, 0], [-J[1, 0] / J[1, 1], 1 / J[1, 1]]])


def grad_ve(q):
    """(dq/dv|_e, dq/de|_v) of a function given in (v, T)."""
    return (sp.Matrix([[sp.diff(q, v), sp.diff(q, T)]]) * Jinv)


gs = grad_ve(sB)
chk.ok(zero(gs[0] - pB / T) and zero(gs[1] - 1 / T),
       "D3.1  s_v = p/T, s_e = 1/T recovered from f (Legendre consistency of A and B)")
H = sp.Matrix([list(grad_ve(gs[0])), list(grad_ve(gs[1]))])
chk.ok(zero(H[0, 1] - H[1, 0]), "       Hessian of s(v,e) is symmetric (Maxwell relation)")
chk.ok(zero(H[1, 1] + 1 / (T ** 2 * cvB)), "P3.3  s_ee = -1/(T^2 c_v)")
dpdv_T = sp.diff(pB, v)
chk.ok(zero(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0] + dpdv_T / (T ** 3 * cvB)), "P3.3  det Hess s(v,e) = -(dp/dv)_T / (T^3 c_v)")
c2_B_v = -v ** 2 * (dpdv_T - T * sp.diff(pB, T) ** 2 / cvB)
c2_from_H = -v ** 2 * T * (H[0, 0] - 2 * pB * H[0, 1] + pB ** 2 * H[1, 1])
chk.ok(zero(c2_B_v - c2_from_H),
       "P3.3  c^2 = -v^2 (dp/dv)_T + v^2 T p_T^2 / c_v  equals the Hessian form (A == B)")

Fr = generic("d", rho, T)                    # f(rho, T)
pR = rho ** 2 * sp.diff(Fr, rho)
eR = Fr - T * sp.diff(Fr, T)
cvR = -T * sp.diff(Fr, T, 2)
pT = sp.diff(pR, T)
c2_R = 2 * rho * sp.diff(Fr, rho) + rho ** 2 * sp.diff(Fr, rho, 2) \
    - rho ** 2 * sp.diff(Fr, rho, T) ** 2 / sp.diff(Fr, T, 2)
chk.ok(zero(c2_R - (sp.diff(pR, rho) + T * pT ** 2 / (rho ** 2 * cvR))),
       "D4.1  c^2 = 2 rho f_r + rho^2 f_rr - rho^2 f_rT^2 / f_TT = p_rho|T + T p_T^2/(rho^2 c_v)")
# implicit-function derivatives of T(rho, e)
T_e = 1 / cvR
T_r = -sp.diff(eR, rho) / cvR
chk.ok(zero(T_r + (pR - T * pT) / (rho ** 2 * cvR)), "P4.2  T_rho|e = -(p - T p_T)/(rho^2 c_v),  T_e|rho = 1/c_v")
p_r_e = sp.diff(pR, rho) + pT * T_r
p_e_r = pT * T_e
chk.ok(zero(p_r_e + pR / rho ** 2 * p_e_r - c2_R),
       "P4.2  (dp/drho)_e + (p/rho^2)(dp/de)_rho from the implicit-function route equals c^2")
gR = Fr + pR / rho
sR = -sp.diff(Fr, T)
g_r_e = sp.diff(gR, rho) + sp.diff(gR, T) * T_r
g_e_r = sp.diff(gR, T) * T_e
chk.ok(zero(g_r_e - (p_r_e / rho - sR * T_r)) and zero(g_e_r - (p_e_r / rho - sR * T_e)),
       "P4.2  g_rho|e = p_rho/rho - s T_rho,  g_e|rho = p_e/rho - s T_e")
# second derivatives of T(rho,e) by differentiating the IFT relation once more
T_ee = (sp.diff(T_e, T) * T_e)
chk.ok(zero(T_ee + sp.diff(cvR, T) / cvR ** 3), "P4.2  T_ee = -(dc_v/dT) / c_v^3")

# ---------------------------------------------------------------------------
# Gibbs form g(p, T): fold of the map (p,T) -> (v,e); no mechanical spinodal
# ---------------------------------------------------------------------------
G = generic("c", p_, T)
vG = sp.diff(G, p_)
eG = G - T * sp.diff(G, T) - p_ * vG
Gpp, GpT, GTT = sp.diff(G, p_, 2), sp.diff(G, p_, T), sp.diff(G, T, 2)
detJ = sp.diff(vG, p_) * sp.diff(eG, T) - sp.diff(vG, T) * sp.diff(eG, p_)
cvG = -T * (Gpp * GTT - GpT ** 2) / Gpp
kTG = -Gpp / vG
chk.ok(zero(detJ + T * (Gpp * GTT - GpT ** 2)) and zero(detJ + vG * kTG * cvG),
       "P2.1  det d(v,e)/d(p,T) = -T (g_pp g_TT - g_pT^2) = -v kappa_T c_v")
c2G = -vG ** 2 / (Gpp - GpT ** 2 / GTT)
chk.ok(zero(c2G + vG ** 2 * GTT / (Gpp * GTT - GpT ** 2))
       and zero(c2G - vG * (-T * GTT) / (cvG * kTG)),
       "P2.1  c^2 = v c_p / (c_v kappa_T): c^2 -> infinity (not 0) where c_v -> 0 with c_p, kappa_T > 0")

# ---------------------------------------------------------------------------
# closed-form equations of state
# ---------------------------------------------------------------------------
Rg, cv0, a_, b_ = sp.symbols("R c_v0 a b", positive=True)
s_ig = cv0 * sp.log(e) - Rg * sp.log(rho)
T_ig = 1 / sp.diff(s_ig, e)
p_ig = -rho ** 2 * sp.diff(s_ig, rho) / sp.diff(s_ig, e)


def c2_rho_e(s):
    sr_, se_ = sp.diff(s, rho), sp.diff(s, e)
    pp = -rho ** 2 * sr_ / se_
    return 2 * pp / rho - rho ** 2 / se_ ** 3 * (
        se_ ** 2 * sp.diff(s, rho, 2) - 2 * se_ * sr_ * sp.diff(s, rho, e) + sr_ ** 2 * sp.diff(s, e, 2))


chk.ok(zero(sp.diff(s_ig, rho, 2) - Rg / rho ** 2),
       "ideal gas: d2s/drho2 = R/rho^2 > 0, so s(rho, e) is not concave although the gas is stable")
chk.ok(zero(T_ig - e / cv0) and zero(p_ig - rho * Rg * T_ig)
       and zero(c2_rho_e(s_ig) - (1 + Rg / cv0) * Rg * T_ig),
       "ideal gas: s = c_v ln e - R ln rho gives T = e/c_v, p = rho R T, c^2 = gamma R T")
# van der Waals with constant c_v:  s = c_v ln(e + a rho) + R ln(1/rho - b)
s_vdw = cv0 * sp.log(e + a_ * rho) + Rg * sp.log(1 / rho - b_)
T_v = 1 / sp.diff(s_vdw, e)
p_v = -rho ** 2 * sp.diff(s_vdw, rho) / sp.diff(s_vdw, e)
chk.ok(zero(p_v - (rho * Rg * T_v / (1 - b_ * rho) - a_ * rho ** 2)),
       "van der Waals: p = rho R T/(1 - b rho) - a rho^2 recovered from s(rho, e)")
c2_vdw = c2_rho_e(s_vdw)
c2_vdw_ref = (1 + Rg / cv0) * Rg * T_v / (1 - b_ * rho) ** 2 - 2 * a_ * rho
chk.ok(zero(c2_vdw - c2_vdw_ref), "van der Waals: c^2 = gamma R T/(1 - b rho)^2 - 2 a rho")

# c^2 > 0 does NOT imply concavity (R3.5): a van der Waals state between the
# isothermal and the adiabatic spinodal.  Reduced units a = 3, b = 1/3, R = 8/3.
num = {a_: 3, b_: sp.Rational(1, 3), Rg: sp.Rational(8, 3), cv0: 4}
st = {rho: 1, e: sp.Rational(9, 10) * 4 - 3}        # rho = rho_c, T = 0.9 T_c
Tn = T_v.subs(num).subs(st)
dpdrho_T = (Rg * T / (1 - b_ * rho) ** 2 - 2 * a_ * rho).subs(num).subs({rho: 1, T: Tn})
c2n = c2_vdw.subs(num).subs(st)
sv_ = s_vdw.subs(rho, 1 / v)
Hn = sp.hessian(sv_, (v, e)).subs(num).subs({v: 1, e: st[e]})
chk.ok(Tn == sp.Rational(9, 10) and dpdrho_T < 0 and c2n > 0 and Hn.det() < 0 and Hn[1, 1] < 0,
       f"R3.5  vdW at rho_c, 0.9 T_c: (dp/drho)_T = {dpdrho_T} < 0, det H = {Hn.det()} < 0 "
       f"(s not concave) but c^2 = {c2n} > 0")

# ---------------------------------------------------------------------------
# chain rule for the patch coordinates (section 8 / 11)
#   q = ln rho,  y = (z - z0)/h,  x = (q - a(y)) / w(y);   S(x, y) -> s(rho, z)
# ---------------------------------------------------------------------------
q, z, z0, h = sp.symbols("q z z0 h", real=True)
af, wf = sp.Function("a"), sp.Function("w")
Sf = sp.Function("S")
y_ = (z - z0) / h
x_ = (q - af(y_)) / wf(y_)
comp = Sf(x_, y_)
X, Y = sp.symbols("X Y")
# hand-coded formulas of the implementation reference
ap, app, wp, wpp = sp.symbols("a1 a2 w1 w2")     # a', a'', w', w''
A0, W0 = sp.symbols("A0 W0")
Sx, Sy, Sxx, Sxy, Syy = sp.symbols("S_x S_y S_xx S_xy S_yy")
xq = 1 / W0
xy = -(ap + X * wp) / W0
xqy = -wp / W0 ** 2
xyy = -(app + X * wpp + 2 * xy * wp) / W0
form = {
    "q": Sx * xq,
    "y": Sx * xy + Sy,
    "qq": Sxx * xq ** 2,
    "qy": Sxx * xq * xy + Sxy * xq + Sx * xqy,
    "yy": Sxx * xy ** 2 + 2 * Sxy * xy + Syy + Sx * xyy,
}
# direct differentiation with concrete generic polynomials for a, w, S
yy_ = sp.Symbol("yy")
a_poly = generic("al", yy_, sp.Integer(1), 3)
w_poly = generic("om", yy_, sp.Integer(1), 3)
S_poly = generic("sg", X, Y, 3)
x_c = (q - a_poly) / w_poly
comp_c = S_poly.subs({X: x_c, Y: yy_}, simultaneous=True)
direct = {"q": sp.diff(comp_c, q), "y": sp.diff(comp_c, yy_), "qq": sp.diff(comp_c, q, 2),
          "qy": sp.diff(comp_c, q, yy_), "yy": sp.diff(comp_c, yy_, 2)}
sub = {A0: a_poly, W0: w_poly, ap: sp.diff(a_poly, yy_), app: sp.diff(a_poly, yy_, 2),
       wp: sp.diff(w_poly, yy_), wpp: sp.diff(w_poly, yy_, 2),
       Sx: sp.diff(S_poly, X), Sy: sp.diff(S_poly, Y), Sxx: sp.diff(S_poly, X, 2),
       Sxy: sp.diff(S_poly, X, Y), Syy: sp.diff(S_poly, Y, 2)}
okc = True
for key in form:
    lhs = form[key].subs(sub, simultaneous=True).subs({X: x_c, Y: yy_}, simultaneous=True)
    okc &= zero(lhs - direct[key])
chk.ok(okc, "P8.1  chain rule through the sheared patch map x = (q - a(y))/w(y) (first and second derivatives)")
# log-density: s_rho = S_q/rho, s_rhorho = (S_qq - S_q)/rho^2
Q = sp.Function("Q")
chk.ok(zero(sp.diff(Q(sp.log(rho)), rho, 2)
            - (sp.diff(Q(q), q, 2) - sp.diff(Q(q), q)).subs(q, sp.log(rho)).doit() / rho ** 2),
       "P8.1  d2/drho2 = (d2/dq2 - d/dq)/rho^2 for q = ln rho")
chk.finish()
