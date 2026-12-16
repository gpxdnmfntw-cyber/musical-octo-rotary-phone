"""T2 Prop. 3.4 / Sec. 3.5 (review item B3): entropy with S_mix needs the Dalton forces; Maxwell-Stefan form;
hyperbolicity of C1 + Dalton forces (n = 3, stiffened-gas water / ideal steam / ideal N2)."""
import math
import numpy as np
import sympy as sp
from t2_model import NPhaseBN, PrimNumpy, Report, SG_PARAMS

rep = Report("t2_dalton")


def dalton_G(M):
    """W-space matrix of the Dalton forces F_j = T_j m_j d_s sigma_j (gas j, work at u_I), F_1 = -sum F_j."""
    n, N = M.n, M.N
    R = [(sp.nsimplify(SG_PARAMS[M.sgnames[k]][0]) - 1) * sp.nsimplify(SG_PARAMS[M.sgnames[k]][2]) for k in range(n)]
    tot = sum(M.m[j] * R[j] for j in range(1, n))
    Wv = sp.Matrix(M.W)
    G = sp.zeros(N, N)
    Ftot = sp.zeros(1, N)
    for j in range(1, n):
        sig = -R[j] * sp.log(M.m[j] * R[j] / tot)
        Fj = M.A * M.T[j] * M.m[j] * sp.Matrix([sig]).jacobian(Wv)
        Ftot += Fj
        G[M.iU(j, 1), :] = -Fj
        G[M.iU(j, 2), :] = -M.uI * Fj
    G[M.iU(0, 1), :] = Ftot
    G[M.iU(0, 2), :] = M.uI * Ftot
    return G


# ------------------------------------------------------------------ 1. sign of the PDE entropy production
print("== 1. two ideal gases, common p and T, strong gas-gas drag K (quasi-steady slip)")
g2, _, cv2, _ = SG_PARAMS["steam"]; g3, _, cv3, _ = SG_PARAMS["n2"]
R2, R3 = (g2 - 1) * cv2, (g3 - 1) * cv3
p, T, K = 1e6, 400.0, 1e6
r2, r3 = p / (R2 * T), p / (R3 * T)
x2 = 0.5
a2, a3 = x2, 1 - x2                       # Amagat = Dalton for ideal gases at common p, T
m2, m3 = a2 * r2, a3 * r3
rho = m2 + m3


def production(dp, dlnx2, dalton):
    dx2 = x2 * dlnx2
    F2 = -p * dx2 if dalton else 0.0      # F_j = T m_j d sigma_j = -p d x_j  (F2 + F3 = 0)
    a = -dp / rho                          # common acceleration (sum of forces: -(a2+a3) dp)
    s = (-a2 * dp + F2 - m2 * a) / K       # slip u2 - u3
    dsig2 = -R2 * dlnx2
    drag = K * s * s / T
    defect = m2 * s * dsig2                # Prop. 3.4(a) with u_ref = u3
    dal = -s * F2 / T if dalton else 0.0   # Lemma 2.1: -(u_j - u_I) F_j / T_j, u_I-terms cancel by Gibbs-Duhem
    return drag + defect + dal, s


for dalton in (False, True):
    vals = [production(100.0, X, dalton)[0] for X in (+1.0, -1.0)]
    print(f"  Dalton={dalton}: production for (dp, dln x2) = (100 Pa/m, +1/m), (100 Pa/m, -1/m): "
          f"{vals[0]:.3e}, {vals[1]:.3e} W/(K m^3)")
    if dalton:
        rep.check(min(vals) >= 0, "with Dalton forces: production = K slip^2/T >= 0 for both gradients")
    else:
        rep.check(min(vals) < 0 < max(vals), "without Dalton forces (S_mix in the entropy): production is sign-indefinite "
                                             "(two-gradient counterexample)")
# no (d x)^2 term without Dalton: production at dp = 0 vanishes identically
rep.check(abs(production(0.0, 5.0, False)[0]) == 0.0,
          "without Dalton forces the quadratic form has no (d_s x)^2 term (zero at d_s p = 0)")
# Maxwell-Stefan: K (u2 - u3) = -p d2, d2 = d x2 + (x2 - w2) d ln p
for dp, X in ((100.0, 1.0), (-300.0, 0.2)):
    s = production(dp, X, True)[1]
    d2 = x2 * X + (x2 - m2 / rho) * dp / p
    rep.check(abs(K * s + p * d2) < 1e-9 * abs(p * d2),
              f"Dalton + drag K: Maxwell-Stefan K(u2-u3) = -p d_2 with D_23 = p x2 x3/K (grad {dp}, {X})")

# ------------------------------------------------------------------ 2. hyperbolicity with Dalton forces
print("== 2. eigenvalues of C1 + Dalton forces, n = 3")
M = NPhaseBN(3, "C1", "sg")
PD = PrimNumpy(M, extra_G=dalton_G(M))
pe, Te = 7e6, 560.0
r2e, r3e = PD.rho_from_pT(1, pe, Te), PD.rho_from_pT(2, pe, Te)
for a1 in (0.3, 1e-6):
    for slip in (0.0, 100.0, 300.0, 600.0):
        w = PD.state([(1 - a1) / 2, (1 - a1) / 2], [700, r2e, r3e], [0, slip / 2, -slip / 2], [pe, pe, pe])
        ev = np.linalg.eigvals(PD.Jw(w))
        rep.check(np.max(np.abs(ev.imag)) < 1e-10 * np.max(np.abs(ev)),
                  f"gas-gas p,T equilibrium, alpha_1={a1:g}, gas-gas slip {slip:.0f} m/s: all eigenvalues real")
        if slip == 0.0:
            re = np.sort(ev.real)
            c = [PD.c(k, w) for k in (1, 2)]
            print(f"    zero slip: gas acoustic speeds {re[-2]:.1f}, {re[-3]:.1f} m/s (without Dalton {c[0]:.1f}, {c[1]:.1f})")
            if a1 == 0.3:
                rep.check(abs(re[-2] - 729.2) < 0.5 and abs(re[-3] - 517.6) < 0.5,
                          "Dalton forces raise the gas acoustic speeds 598/483 -> 729/518 m/s at equilibrium")
first = None
for slip in np.arange(0, 1500, 25.0):
    w = PD.state([0.35, 0.35], [700, r2e, r3e], [0, slip / 2, -slip / 2], [pe, pe, pe])
    if np.max(np.abs(np.linalg.eigvals(PD.Jw(w)).imag)) > 1e-7 * 1838:
        first = slip
        break
print(f"    at gas-gas p,T equilibrium the first complex pair appears at slip ~ {first} m/s "
      f"(= {first / 482.7:.2f} x min gas sound speed)")
rep.check(first is not None and first > 2 * 482.7, "at gas-gas p,T equilibrium: real for slip < 2 c_gas,min")

rng = np.random.default_rng(5)
bad, nstate = [], 3000
for it in range(nstate):
    if it % 3:
        a = rng.dirichlet([1, 1, 1])
    else:
        a = np.zeros(3); a[0] = 1e-6; a[1] = (1 - 1e-6) * rng.uniform(.01, .99); a[2] = 1 - a[0] - a[1]
    rr = [r0 * rng.uniform(.3, 3) for r0 in (700., 40., 60.)]
    uu = list(rng.uniform(-200, 200, 3))
    pp = list(7e6 * rng.uniform(.3, 3, 3))
    w = PD.state([a[1], a[2]], rr, uu, pp)
    ev = np.linalg.eigvals(PD.Jw(w))
    im = np.max(np.abs(ev.imag))
    if im > 1e-7 * max(PD.c(k, w) for k in range(3)):
        T2, T3 = PD.T(1, w), PD.T(2, w)
        bad.append((im, abs(uu[1] - uu[2]), max(pp[1] / pp[2], pp[2] / pp[1]), max(T2 / T3, T3 / T2)))
print(f"    random far-from-equilibrium states: complex eigenvalues in {len(bad)}/{nstate}")
for b in sorted(bad)[-5:]:
    print(f"      max|Im| {b[0]:.1f} m/s, gas-gas slip {b[1]:.0f} m/s, p ratio {b[2]:.2f}, T ratio {b[3]:.2f}")
rep.check(0 < len(bad) < 0.01 * nstate, "C1 + Dalton is only conditionally hyperbolic (rare complex pairs far from equilibrium)")
rep.check(min(b[1] for b in bad) > 150 and max(b[0] for b in bad) < 50,
          f"complex pairs need gas-gas slip > 150 m/s (min {min(b[1] for b in bad):.0f}); |Im| < 50 m/s")
print(f"    min T ratio among complex states {min(b[3] for b in bad):.2f}, min p ratio {min(b[2] for b in bad):.2f}")
rep.finish()
