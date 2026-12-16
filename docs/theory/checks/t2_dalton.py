"""T2 Prop. 3.4 / Sec. 3.5: entropy with S_mix needs Dalton forces; the gas-gas pairwise Dalton force (Prop. 3.6)
is entropy-neutral for every n (checked n = 3, 4), puts no force on the liquid (bounded trace-liquid acceleration
for T_2 != T_3), reduces to Maxwell-Stefan at common T; hyperbolicity of C1 + Dalton forces; closed-form face
integral of the Dalton term (Sec. 9.9, D15).

Negative control throughout: the earlier 'liquid-reaction' form F_j = T_j m_j d_s sigma_j, F_1 = -sum F_j.
"""
import math
import numpy as np
import sympy as sp
import mpmath as mp
from t2_model import NPhaseBN, PrimNumpy, Report, SG_PARAMS, dalton_G

rep = Report("t2_dalton")


def eta_flux(P, w):
    """entropy (with S_mix) and its flux per unit length, w-space, complex-step safe."""
    M, n = P.M, P.n
    A = w[-1]
    al = [1 - sum(w[:n - 1])] + list(w[:n - 1])
    st = []
    for k in range(n):
        g, pinf, cv, _ = SG_PARAMS[M.sgnames[k]]
        r, u, p = w[n - 1 + 3 * k: n + 2 + 3 * k]
        st.append((al[k] * r, u, cv * np.log((p + pinf) / r**g), (g - 1) * cv))
    N = sum(st[k][0] * st[k][3] for k in range(1, n))
    eta = flx = 0
    for k in range(n):
        m, u, s, Rk = st[k]
        sig = 0 if k == 0 else -Rk * np.log(m * Rk / N)
        eta = eta + A * m * (s + sig)
        flx = flx + A * m * u * (s + sig)
    return eta, flx


def entropy_residual(P, w, ws):
    """d_t eta + d_s F_eta for a smooth solution of the homogeneous system (complex-step gradients)."""
    wt = -P.Jw(w) @ ws
    r = 0.0
    h = 1e-30
    for j in range(len(w)):
        wc = w.astype(complex); wc[j] += 1j * h
        e, f = eta_flux(P, wc)
        r += e.imag / h * wt[j] + f.imag / h * ws[j]
    return r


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


# ------------------------------------------------------------------ 2. entropy neutrality, n = 3 and n = 4
print("== 2. entropy identity d_t eta + d_s F_eta = 0 (eta with S_mix) at random states and gradients")
rng = np.random.default_rng(7)
MODELS = {}
for n in (3, 4):
    M = NPhaseBN(n, "C1", "sg")
    forms = {"none": None, "pair b=T_i/(T_j+T_i)": dalton_G(M, "pair", "T"), "pair b=1/2": dalton_G(M, "pair", "half"),
             "pair b=1": dalton_G(M, "pair", 1), "liquid reaction (control)": dalton_G(M, "liquid")}
    if n == 4:
        forms["single carrier = steam (control)"] = dalton_G(M, "carrier", 1)
    MODELS[n] = (M, {k: PrimNumpy(M, extra_G=G) for k, G in forms.items()})


def random_state(P, rng, n, a1=None):
    a = rng.dirichlet([1] * n)
    if a1 is not None:
        a = a * (1 - a1) / (1 - a[0]); a[0] = a1
    T = [rng.uniform(300, 550)] + list(rng.uniform(300, 700, n - 1))
    p = list(rng.uniform(1e6, 1e7, n))
    u = list(rng.uniform(-80, 80, n))
    rho = [P.rho_from_pT(k, p[k], T[k]) for k in range(n)]
    return P.state(list(a[1:]), rho, u, p, A=rng.uniform(0.5, 2))


for n in (3, 4):
    M, Ps = MODELS[n]
    res = {k: [] for k in Ps}
    for it in range(150):
        w = random_state(Ps["none"], rng, n)
        ws = rng.normal(size=len(w)) * np.abs(w) * 0.5
        ws[:n - 1] = rng.normal(size=n - 1) * 0.3
        for k, P in Ps.items():
            res[k].append(entropy_residual(P, w, ws))
    ref = max(abs(r) for r in res["none"])
    for k, r in res.items():
        r = np.array(r)
        print(f"  n={n} {k:34s}: max|residual| = {np.max(np.abs(r)):.2e} W/(K m^2)  (#<0: {np.sum(r < 0)}, #>0: {np.sum(r > 0)})")
    rep.check(min(res["none"]) < 0 < max(res["none"]), f"n={n}: without Dalton forces the S_mix defect has both signs")
    for k in Ps:
        if k != "none":
            rep.check(max(abs(x) for x in res[k]) < 1e-9 * ref,
                      f"n={n}, {k}: entropy-neutral (residual / no-Dalton defect < 1e-9)")

# ------------------------------------------------------------------ 3. no force on the liquid: trace-liquid probe
print("== 3. trace liquid at a composition front with T_2 != T_3 (reviewer probe: 1 MPa, p_2 = p_3, d a_2 = -d a_3 = 1/m)")
M3, P3 = MODELS[3]
acc = {}
for a1 in (1e-2, 1e-4, 1e-6, 1e-8):
    for T2, T3 in ((500.0, 300.0), (500.0, 500.0)):
        line = []
        for k in ("liquid reaction (control)", "pair b=T_i/(T_j+T_i)", "pair b=1"):
            P = P3[k]
            w = P.state([(1 - a1) / 2, (1 - a1) / 2], [900.0, P.rho_from_pT(1, 1e6, T2), P.rho_from_pT(2, 1e6, T3)],
                        [0.0, 0.0, 0.0], [1e6, 1e6, 1e6])
            ws = np.zeros(len(w)); ws[0] = 1.0; ws[1] = -1.0
            wt = -P.Jw(w) @ ws
            acc[(k, a1, T2 - T3)] = wt
            line.append(f"{k.split(' (')[0]}: {wt[3]:+.2e}")
        print(f"  alpha_1={a1:.0e}, T2/T3={T2:.0f}/{T3:.0f}: du_1/dt " + ", ".join(line))
L = [abs(acc[("liquid reaction (control)", a1, 200.0)][3]) for a1 in (1e-2, 1e-8)]
rep.check(L[0] > 1e4 and abs(L[1] / L[0] / 1e6 - 1) < 1e-3,
          f"control (reaction on the liquid): du_1/dt = {L[1]:.2e} m/s^2 at alpha_1 = 1e-8, ~ 1/alpha_1")
rep.check(all(abs(acc[(k, a1, dT)][3]) < 1e-6 for k in ("pair b=T_i/(T_j+T_i)", "pair b=1")
              for a1 in (1e-2, 1e-4, 1e-6, 1e-8) for dT in (0.0, 200.0)),
          "gas-gas pairwise form: du_1/dt = 0 for every alpha_1 and T_2/T_3 (no liquid reaction)")
rep.check(all(abs(acc[("liquid reaction (control)", a1, 0.0)][3]) < 1e-6 * L[0] for a1 in (1e-2, 1e-8)),
          "at T_2 = T_3 the liquid reaction vanishes (Gibbs-Duhem): both forms agree")
g2 = [acc[("pair b=T_i/(T_j+T_i)", a1, 200.0)][6] for a1 in (1e-2, 1e-8)]
print(f"  pairwise form: steam acceleration {g2[0]:.3e} / {g2[1]:.3e} m/s^2 (alpha_1 = 1e-2 / 1e-8): bounded, O(R T d ln x)")
rep.check(abs(g2[1] / g2[0] - 1) < 2e-2, "pairwise form: gas accelerations independent of alpha_1")
# common T: the two forms coincide as matrices
w = P3["none"].state([0.3, 0.4], [800.0, 4.0, 6.0], [1.0, 20.0, -10.0], [7e6, 7e6, 7e6])
T2 = P3["none"].T(1, w); w[10] = (T2 * (SG_PARAMS["n2"][0] - 1) * SG_PARAMS["n2"][2] * w[8])
d = np.max(np.abs(P3["pair b=T_i/(T_j+T_i)"].Jw(w) - P3["liquid reaction (control)"].Jw(w))[[3, 6, 9]])
rep.check(abs(P3["none"].T(2, w) / T2 - 1) < 1e-12 and d < 1e-9 * np.max(np.abs(P3["none"].Jw(w))),
          "at a common gas temperature (and u_I = u_1 = V) the pairwise force equals T_j m_j d_s sigma_j: momentum rows agree")

# ------------------------------------------------------------------ 4. n = 4: the single-carrier variant is singular
print("== 4. n = 4, trace steam between N2 (500 K) and gas4 (300 K): per-mass steam force")
M4, P4 = MODELS[4]
st = {}
for x in (1e-3, 1e-5, 1e-7):
    out = []
    for k in ("single carrier = steam (control)", "pair b=T_i/(T_j+T_i)"):
        P = P4[k]
        a2 = x
        w = P.state([a2, (0.7 - a2) / 2, (0.7 - a2) / 2],
                    [900.0, P.rho_from_pT(1, 1e6, 400.0), P.rho_from_pT(2, 1e6, 500.0), P.rho_from_pT(3, 1e6, 300.0)],
                    [0.0] * 4, [1e6] * 4)
        ws = np.zeros(len(w)); ws[1] = 1.0; ws[2] = -1.0
        st[(k, x)] = (-P.Jw(w) @ ws)[7]
        out.append(f"{k.split(' (')[0]}: {st[(k, x)]:+.2e}")
    print(f"  alpha_steam={x:.0e}: du_2/dt " + ", ".join(out))
r = st[("single carrier = steam (control)", 1e-7)] / st[("single carrier = steam (control)", 1e-3)]
rep.check(abs(abs(r) / 1e4 - 1) < 1e-2, "single-gas-carrier variant: trace-carrier acceleration ~ 1/alpha_carrier (same defect, one level down)")
rep.check(abs(st[("pair b=T_i/(T_j+T_i)", 1e-7)]) < 2 * abs(st[("pair b=T_i/(T_j+T_i)", 1e-3)]) + 1.0,
          "pairwise form: trace-steam acceleration bounded")

# b = 1 oriented with the NCG coefficient: no steam EOS quantity enters (IF97 steam, Sec. 9.9)
Gb1 = dalton_G(M3, "pair", 1)
rep.check(all(M3.e[1] not in Gb1[M3.iU(k, c), j].free_symbols for k in range(3) for c in (1, 2) for j in range(M3.N)),
          "b = 1 (work at the steam velocity, coefficient -alpha_i p_i (d x_j - x_j d ln x_i)): free of the steam EOS")

# ------------------------------------------------------------------ 5. hyperbolicity of C1 + Dalton forces
print("== 5. eigenvalues of C1 + Dalton forces, n = 3")
PD = P3["pair b=T_i/(T_j+T_i)"]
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
nstate = 4000
bad = {k: [] for k in ("pair b=T_i/(T_j+T_i)", "pair b=1", "liquid reaction (control)")}
for it in range(nstate):
    a = rng.dirichlet([1, 1, 1]) if it % 3 else np.array([1e-6, 0, 0])
    if not it % 3:
        a[1] = (1 - 1e-6) * rng.uniform(.01, .99); a[2] = 1 - a[0] - a[1]
    T = [rng.uniform(300, 550)] + list(rng.uniform(300, 700, 2))
    pp = list(7e6 * rng.uniform(.3, 3, 3))
    uu = list(rng.uniform(-400, 400, 3))
    for k in bad:
        P = P3[k]
        w = P.state([a[1], a[2]], [P.rho_from_pT(j, pp[j], T[j]) for j in range(3)], uu, pp)
        ev = np.linalg.eigvals(P.Jw(w))
        im = np.max(np.abs(ev.imag))
        cmin = min(P.c(1, w), P.c(2, w))
        if im > 1e-7 * max(P.c(j, w) for j in range(3)):
            bad[k].append((im, abs(uu[1] - uu[2]) / cmin))
for k, b in bad.items():
    print(f"    {k:28s}: complex eigenvalues in {len(b)}/{nstate} states (u in +-400 m/s, T 300-700 K, p x[0.3,3])"
          + (f"; smallest gas-gas slip/c_g,min {min(x[1] for x in b):.2f}, max|Im| {max(x[0] for x in b):.1f} m/s" if b else ""))
rep.check(len(bad["pair b=T_i/(T_j+T_i)"]) == 0 and len(bad["pair b=1"]) == 0,
          "pairwise gas-gas forms: no complex eigenvalue in the sample")
rep.check(len(bad["liquid reaction (control)"]) > 0 and min(x[1] for x in bad["liquid reaction (control)"]) > 0.5,
          "control (liquid reaction): complex pairs, only beyond gas-gas slip ~ c_g,min")

# ------------------------------------------------------------------ 6. closed-form face integral of the Dalton term
print("== 6. Dalton face term, ideal gases: int_0^1 P(t) dx/(x_L + t dx) dt in closed form (Sec. 9.9, D15)")
mp.mp.dps = 40


def dalton_face(coefs, xL, dx):
    """polynomial division + one log term; series branch for |dx| << x_L (as for a logarithmic mean)."""
    P = np.poly1d(coefs)
    if abs(dx) < 1e-3 * abs(xL):
        e = dx / xL
        return e * sum((-e)**k * np.polyint(P * np.poly1d([1] + [0] * k))(1) for k in range(8))
    Q, R = np.polydiv(P, np.poly1d([dx, xL]))
    return dx * np.polyint(Q)(1) + R.coeffs[-1] * math.log((xL + dx) / xL)


def cc_rule(Mn):
    """Clenshaw-Curtis on [0, 1] with Mn+1 CGL nodes (measurement only)."""
    k = np.arange(Mn + 1); x = np.cos(np.pi * k / Mn); w = np.zeros(Mn + 1)
    for i in range(Mn + 1):
        s = sum((1 if j in (0, Mn) else 2) * math.cos(j * math.pi * i / Mn) / (1 - j * j) for j in range(0, Mn + 1, 2))
        w[i] = s / Mn * (0.5 if i in (0, Mn) else 1) * 2
    return 0.5 * (x + 1), 0.5 * w


rng = np.random.default_rng(3)
worst = 0.0
for ratio in (1.0001, 1.0 + 1e-6, 2.0, 10.0, 1e4, 1e-4):
    lin = lambda L, R: np.poly1d([R - L, L])
    Pp = -(lin(1.0, rng.uniform(1, 2)) * lin(*rng.uniform(.1, .5, 2)) * lin(*rng.uniform(1e6, 2e6, 2)) * lin(*rng.uniform(-20, 20, 2)))
    xL = 0.3 if 1e-3 < ratio < 1e3 else (1e-5 if ratio > 1 else 0.5)
    dx = xL * ratio - xL
    ex = mp.quad(lambda t: mp.polyval([mp.mpf(float(c)) for c in Pp.coeffs], t) * mp.mpf(dx) / (mp.mpf(xL) + t * mp.mpf(dx)), [0, 1])
    err = abs(dalton_face(Pp.coeffs, xL, dx) - float(ex)) / abs(float(ex))
    worst = max(worst, err)
    cc = []
    for Mn in (4, 8, 16, 32):
        t, wq = cc_rule(Mn)
        cc.append(abs(np.sum(wq * Pp(t) * dx / (xL + t * dx)) - float(ex)) / abs(float(ex)))
    print(f"  x_R/x_L = {ratio:<9.6g}: closed form rel. err {err:.1e}; Clenshaw-Curtis (measured) 5/9/17/33 nodes: "
          + ", ".join(f"{e:.1e}" for e in cc))
rep.check(worst < 1e-13, f"closed-form Dalton face term (degree-4 numerator, energy row) agrees with 40-digit quadrature ({worst:.1e})")
rep.finish()
