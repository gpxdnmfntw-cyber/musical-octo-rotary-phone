"""T2 checks: sound-speed hierarchy (subcharacteristic ordering) and the low-Mach divergence identity.

Claims checked (T2 section numbers):
  Prop 4.6  Wood (pressure-relaxed, one velocity) speed <= frozen speed: rho c_W^2 <= sum alpha_k rho_k c_k^2.
  Remark 4.7  c_W can be far below every phase speed (water/steam example printed).
  Prop 3.5  ideal-gas mixture: p-T-relaxed speed <= p-relaxed (Wood) speed <= frozen speed.
  Prop 8.1  (incl. relaxation source part) sum_k alpha_k/(rho_k c_k^2) x (pressure equation of phase k) gives
            (1/A) d_s(A sum_k alpha_k u_k) + sum_k alpha_k D_k p_k/(rho_k c_k^2) = sources, the
            closure term vanishing for C1 identically and for C2 at pressure equilibrium.
"""
import random
import sympy as sp
from t2_model import Report

R = Report("t2_subchar")
random.seed(3)

ok = True
for trial in range(20000):
    n = random.randint(2, 5)
    a = [random.random() for _ in range(n)]; s = sum(a); a = [x / s for x in a]
    rho = [10 ** random.uniform(-1, 3) for _ in range(n)]
    c = [10 ** random.uniform(2, 3.3) for _ in range(n)]
    rm = sum(x * y for x, y in zip(a, rho))
    cW2 = 1 / (rm * sum(x / (y * z * z) for x, y, z in zip(a, rho, c)))
    cf2 = sum(x * y * z * z for x, y, z in zip(a, rho, c)) / rm
    ok &= cW2 <= cf2 * (1 + 1e-12)
R.check(ok, "Wood speed <= frozen speed (20000 random n-phase states, n = 2..5)")

# water/steam example: Wood speed below both phase speeds
a1, r1, c1, r2, c2 = 0.5, 740.0, 1000.0, 40.0, 470.0
rm = a1 * r1 + (1 - a1) * r2
cW = (1 / (rm * (a1 / (r1 * c1**2) + (1 - a1) / (r2 * c2**2)))) ** 0.5
print(f"INFO Wood speed, alpha=0.5, rho=(740,40), c=(1000,470) m/s: c_W = {cW:.1f} m/s")
R.check(cW < min(c1, c2), "Wood speed can be below all phase speeds (example)")

# ideal-gas mixture hierarchy
ok = True
for trial in range(20000):
    n = random.randint(2, 4)
    x = [random.random() for _ in range(n)]; s = sum(x); x = [v / s for v in x]
    g = [random.uniform(1.05, 1.7) for _ in range(n)]
    # molar heat capacities C_v = R/(g-1) (R = 1); Amagat volume fractions = mole fractions
    Cv = [1 / (gi - 1) for gi in g]
    gmix = 1 + 1 / sum(xi * ci for xi, ci in zip(x, Cv))       # p,T-relaxed
    gW = 1 / sum(xi / gi for xi, gi in zip(x, g))               # p-relaxed (Wood): rho c^2 = gW p
    # frozen: rho c_f^2 = sum alpha_k rho_k c_k^2 = sum x_k g_k p
    gf = sum(xi * gi for xi, gi in zip(x, g))
    ok &= gmix <= gW * (1 + 1e-12) and gW <= gf * (1 + 1e-12)
R.check(ok, "ideal-gas mixture: gamma_pT <= gamma_Wood <= gamma_frozen (rho c^2 = gamma p)")

# divergence identity (symbolic)
n = 3
al = sp.symbols("a1:4", positive=True); rho = sp.symbols("r1:4", positive=True)
c = sp.symbols("c1:4", positive=True); u = sp.symbols("u1:4"); G = sp.symbols("G1:4")
p = sp.symbols("p1:4"); Dp = sp.symbols("Dp1:4"); A, dA = sp.symbols("A dA", positive=True)
da = sp.symbols("da1:4"); du = sp.symbols("du1:4")
uI = sp.Symbol("uI")
# M_k for C1 (u_I = u_1) and general F_k = p_k da_k - M_k
for clo in ["C1", "C2"]:
    if clo == "C1":
        Mk = [-(p[1] * da[1] + p[2] * da[2]), p[1] * da[1], p[2] * da[2]]
        subs = {uI: u[0]}
    else:
        T = sp.symbols("T1:4", positive=True); m = [al[k] * rho[k] for k in range(n)]
        th = [m[k] * T[k] / sum(m[j] * T[j] for j in range(n)) for k in range(n)]
        Mk = [p[k] * da[k] - th[k] * sum(p[j] * da[j] for j in range(n)) for k in range(n)]
        subs = {uI: sum(m[k] * u[k] for k in range(n)) / sum(m)}
    F = [p[k] * da[k] - Mk[k] for k in range(n)]
    rows = [Dp[k] + rho[k] * c[k]**2 * du[k] + rho[k] * c[k]**2 * (u[k] - uI) * da[k] / al[k]
            - G[k] * (u[k] - uI) * F[k] / al[k] + rho[k] * c[k]**2 * u[k] * dA / A for k in range(n)]
    lhs = sum(al[k] / (rho[k] * c[k]**2) * rows[k] for k in range(n))
    div = sum(al[k] * du[k] + u[k] * da[k] for k in range(n)) + sum(al[k] * u[k] for k in range(n)) * dA / A
    rhs = div + sum(al[k] * Dp[k] / (rho[k] * c[k]**2) for k in range(n)) \
        - sum(G[k] * (u[k] - uI) * F[k] / (rho[k] * c[k]**2) for k in range(n))
    constraint = {da[0]: -da[1] - da[2]}
    ok1 = sp.simplify((lhs - rhs - uI * sum(da)).subs(constraint)) == 0
    closure_term = sum(G[k] * (u[k] - uI) * F[k] / (rho[k] * c[k]**2) for k in range(n)).subs(subs).subs(constraint)
    if clo == "C2":
        closure_term = closure_term.subs({p[1]: p[0], p[2]: p[0]})
    ok2 = sp.simplify(closure_term) == 0
    R.check(ok1, f"{clo}: weighted sum of pressure equations = divergence of A-weighted volume flux + sum alpha D_k p_k/(rho c^2) - closure term")
    R.check(ok2, f"{clo}: closure term vanishes ({'identically' if clo == 'C1' else 'at pressure equilibrium'})")

# source part of Prop 8.1 (single phase, generic EOS p(rho,e)): alpha/(rho c^2) * dp/dt|_src
a_, r_, u_, e_, p_, pr, pe = sp.symbols("alpha rho u e p p_rho p_e", positive=True)
Gm, Rv, Mv, Ev = sp.symbols("Gamma R M E_src", real=True)
m_ = a_ * r_
rdot = (Gm - r_ * Rv) / a_
edot = (Ev - u_ * Mv + (u_**2 / 2 - e_) * Gm) / m_
c2 = pr + p_ * pe / r_**2
Ups = pe / r_
h_ = e_ + p_ / r_
lhs = a_ / (r_ * c2) * (pr * rdot + pe * edot)
rhs = Gm / r_ - Rv + Ups * (Ev - u_ * Mv + (u_**2 / 2 - h_) * Gm + p_ * Rv) / (r_ * c2)
R.check(sp.simplify(lhs - rhs) == 0,
        "Prop 8.1 source part: alpha p_dot/(rho c^2) = Gamma/rho - R + Ups (E - u M + (u^2/2 - h) Gamma + p R)/(rho c^2)")

R.finish()
