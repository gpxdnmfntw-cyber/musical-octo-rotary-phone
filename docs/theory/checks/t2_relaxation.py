"""T2 checks: entropy-consistent n-phase relaxation (pressure, velocity, heat, mass/Gibbs),
mixing entropy of miscible gas phases, alpha-scaled rates, positivity, equilibria.

Claims checked (T2 section numbers):
  Prop 4.2  conservation of mixture mass (per species), momentum, energy by every elementary process.
  Prop 4.3  entropy production of each process = (rate coefficient) x (positive weight) x (difference)^2,
            for arbitrary convex interface weights (generic EOS, symbolic).
  Prop 3.4  with the ideal mixing entropy of the gas phases, the mass-transfer affinity contains
            R_2 ln x_2 and production = nu X^2 >= 0; Gibbs-Duhem identity sum_j m_j d sigma_j = 0.
  Prop 3.3  equilibrium of the relaxation ODE: p, u, T equal, g_1(p,T) = g_2(x_2 p, T)
            (saturation at the steam partial pressure), Amagat split alpha_j/alpha_g = x_j.
  Prop 4.5  alpha-scaled rates: trace phase stays positive, entropy non-decreasing, trace phase
            intensive state is slaved (relaxes at an alpha-independent rate).
"""
import math
import random
import numpy as np
import sympy as sp
from t2_model import NPhaseBN, Report, is_zero, SG_PARAMS

R = Report("t2_relaxation")

# ------------------------------------------------------------------ symbolic, generic EOS, n = 3
M = NPhaseBN(3, "C1", eos="generic")
n, A, N = M.n, M.A, M.N
y = M.eta_q()                                   # d eta / dq (phase entropies)
p, T, u = M.p, M.T, M.u
mass, mom, en = M.mixture_rows()

# mixing entropy of gas phases 2..n (ideal mixing, per unit length): -sum_j U_j1 R_j ln x_j
Rg = sp.symbols("R2:%d" % (n + 1), positive=True)
U1 = [A * M.m[k] for k in range(n)]
den = sum(U1[j] * Rg[j - 1] for j in range(1, n))
x = [None] + [U1[j] * Rg[j - 1] / den for j in range(1, n)]
sigma = [0] + [-Rg[j - 1] * sp.log(x[j]) for j in range(1, n)]
# gradient of the mixing entropy w.r.t. q: only mass components of gas phases
ymix = sp.zeros(1, N)
for j in range(1, n):
    ymix[0, M.iU(j, 0)] = sigma[j]

# verify d(S_mix)/dU_j1 = sigma_j and Gibbs-Duhem
Uv = sp.symbols("V1:%d" % (n + 1), positive=True)
Smix = -sum(Uv[j] * Rg[j - 1] * sp.log(Uv[j] * Rg[j - 1] / sum(Uv[i] * Rg[i - 1] for i in range(1, n)))
            for j in range(1, n))
ok = True
for j in range(1, n):
    xs = Uv[j] * Rg[j - 1] / sum(Uv[i] * Rg[i - 1] for i in range(1, n))
    ok &= sp.simplify(sp.diff(Smix, Uv[j]) + Rg[j - 1] * sp.log(xs)) == 0
GD = sum(Uv[j] * sp.diff(Smix, Uv[j], Uv[i]) for j in range(1, n) for i in [1])
ok &= sp.simplify(GD) == 0
R.check(ok, "mixing entropy: dS_mix/dm_j = -R_j ln x_j and Gibbs-Duhem sum_j m_j d sigma_j = 0")


def vec(**entries):
    v = sp.zeros(N, 1)
    for (i, val) in entries.get("items", []):
        v[i] += val
    return v


def da_col(k):
    """column index & sign for 'alpha_k increases' in independent alpha coordinates."""
    return None if k == 0 else k - 1


def process_pressure(k, l, a):
    """volume transfer xi: alpha_k += xi, alpha_l -= xi; work pi = a p_k + (1-a) p_l."""
    K = sp.Symbol(f"Kp{k+1}{l+1}", nonnegative=True)
    xi = K * (p[k] - p[l])
    pi = a * p[k] + (1 - a) * p[l]
    S = sp.zeros(N, 1)
    if k > 0: S[k - 1] += xi
    if l > 0: S[l - 1] -= xi
    S[M.iU(k, 2)] += -A * pi * xi
    S[M.iU(l, 2)] += A * pi * xi
    prod = A * K * (p[k] - p[l])**2 * ((1 - a) / T[k] + a / T[l])
    return S, prod


def process_velocity(k, l, b):
    D = sp.Symbol(f"Du{k+1}{l+1}", nonnegative=True)
    F = D * (u[l] - u[k])
    V = b * u[k] + (1 - b) * u[l]
    S = sp.zeros(N, 1)
    S[M.iU(k, 1)] += A * F; S[M.iU(l, 1)] -= A * F
    S[M.iU(k, 2)] += A * F * V; S[M.iU(l, 2)] -= A * F * V
    prod = A * D * (u[l] - u[k])**2 * ((1 - b) / T[k] + b / T[l])
    return S, prod


def process_heat(k, l):
    H = sp.Symbol(f"H{k+1}{l+1}", nonnegative=True)
    Q = H * (T[l] - T[k])
    S = sp.zeros(N, 1)
    S[M.iU(k, 2)] += A * Q; S[M.iU(l, 2)] -= A * Q
    prod = A * H * (T[l] - T[k])**2 / (T[k] * T[l])
    return S, prod


def process_mass(k, l, with_mix):
    """mass transfer from l to k at fixed alpha, momentum velocity U, energy e_I + U^2/2."""
    nu = sp.Symbol(f"nu{k+1}{l+1}", nonnegative=True)
    eI, Uu = sp.symbols("e_I U_I", real=True)
    X = (eI + (Uu - u[k])**2 / 2 - M.g(k)) / T[k] - (eI + (Uu - u[l])**2 / 2 - M.g(l)) / T[l]
    if with_mix:
        X += sigma[k] - sigma[l]
    G = nu * X
    S = sp.zeros(N, 1)
    S[M.iU(k, 0)] += A * G; S[M.iU(l, 0)] -= A * G
    S[M.iU(k, 1)] += A * G * Uu; S[M.iU(l, 1)] -= A * G * Uu
    S[M.iU(k, 2)] += A * G * (eI + Uu**2 / 2); S[M.iU(l, 2)] -= A * G * (eI + Uu**2 / 2)
    prod = A * nu * X**2
    return S, prod


a_w, b_w = sp.symbols("a b", real=True)   # interface weights (entropy needs 0 <= a, b <= 1)
procs = []
pairs = [(k, l) for k in range(n) for l in range(k + 1, n)]
for k, l in pairs:
    procs.append((f"pressure ({k+1},{l+1})", process_pressure(k, l, a_w)))
    procs.append((f"velocity ({k+1},{l+1})", process_velocity(k, l, b_w)))
    procs.append((f"heat ({k+1},{l+1})", process_heat(k, l)))
procs.append(("mass (1<-2), no mixing entropy", process_mass(0, 1, False)))
procs.append(("mass (1<-2), with gas mixing entropy", process_mass(0, 1, True)))

for name, (S, prod) in procs:
    cons = is_zero(sum(S[i] for i in mom)) and is_zero(sum(S[i] for i in en))
    # mass: per species (water substance = phases 1,2; each NCG separately)
    cons &= is_zero(S[M.iU(0, 0)] + S[M.iU(1, 0)]) and all(is_zero(S[M.iU(j, 0)]) for j in range(2, n))
    R.check(cons, f"{name}: conserves water mass, each NCG mass, mixture momentum and energy")
    yy = y + (ymix if "with gas mixing" in name else sp.zeros(1, N))
    P = (yy * S)[0]
    R.check(is_zero(P - prod), f"{name}: entropy production = explicit non-negative quadratic form")

# T-weighted interface values: a = T_l/(T_k+T_l) gives weight 2/(T_k+T_l)
k, l = 0, 1
aT = T[l] / (T[k] + T[l])
R.check(is_zero((1 - aT) / T[k] + aT / T[l] - 2 / (T[k] + T[l])),
        "T-weighted interface value a = T_l/(T_k+T_l): weight (1-a)/T_k + a/T_l = 2/(T_k+T_l)")

# transport defect of the mixing entropy: d_t S + d_s(sum sigma_j m_j u_j) = sum m_j u_j d_s sigma_j
#   = sum m_j (u_j - u_ref) d_s sigma_j  (reference-independent by Gibbs-Duhem); Dalton force cancels it.
s_ = sp.Symbol("s")
mf = [sp.Function(f"m{j}")(s_) for j in range(2, n + 1)]
uf = [sp.Function(f"w{j}")(s_) for j in range(2, n + 1)]
Tf = [sp.Function(f"T{j}")(s_) for j in range(2, n + 1)]
uref = sp.Function("uI")(s_)
den = sum(mf[j] * Rg[j] for j in range(n - 1))
sig = [-Rg[j] * sp.log(mf[j] * Rg[j] / den) for j in range(n - 1)]
defect = sum(mf[j] * uf[j] * sp.diff(sig[j], s_) for j in range(n - 1))
defect_ref = sum(mf[j] * (uf[j] - uref) * sp.diff(sig[j], s_) for j in range(n - 1))
R.check(sp.simplify(defect - defect_ref) == 0, "mixing-entropy transport defect is independent of the reference velocity")
Fd = [Tf[j] * mf[j] * sp.diff(sig[j], s_) for j in range(n - 1)]       # Dalton force on gas j, work at u_ref
phase_ent = sum(-(uf[j] - uref) * Fd[j] / Tf[j] for j in range(n - 1))
R.check(sp.simplify(defect_ref + phase_ent) == 0,
        "Dalton force F_j = T_j m_j d_s sigma_j (work at u_I = u_1, reaction -sum F_j on liquid) cancels the defect")
# for equal T and ideal gases F_j = -p d_s x_j (partial-pressure correction)
Tc, pc = sp.symbols("Tc pc", positive=True)
xj = [mf[j] * Rg[j] / den for j in range(n - 1)]
okD = True
for j in range(n - 1):
    Fj = (Fd[j].subs(Tf[j], Tc))
    okD &= sp.simplify(Fj + den * Tc * sp.diff(xj[j], s_)) == 0      # p = T sum m_i R_i (ideal gases)
R.check(okD, "for ideal gases at common T: F_j = -p d_s x_j (Dalton minus Amagat force)")

# ------------------------------------------------------------------ numerics: alpha-scaled relaxation ODE
names = ["water", "steam", "n2"]
gam = np.array([SG_PARAMS[s][0] for s in names]); pinf = np.array([SG_PARAMS[s][1] for s in names])
cv = np.array([SG_PARAMS[s][2] for s in names]); qq = np.array([SG_PARAMS[s][3] for s in names])
Rgas = (gam - 1) * cv        # gas constants of the ideal (pinf = 0) phases


def prim(z):
    a = np.array([1 - z[0] - z[1], z[0], z[1]])
    U = z[2:].reshape(3, 3)
    m = U[:, 0]; uu = U[:, 1] / m; e = U[:, 2] / m - uu**2 / 2
    rho = m / a
    pp = (gam - 1) * rho * (e - qq) - gam * pinf
    TT = (pp + pinf) / ((gam - 1) * rho * cv)
    ss = cv * np.log((pp + pinf) / rho**gam)
    g = e + pp / rho - TT * ss
    return a, m, uu, e, rho, pp, TT, ss, g


def entropy(z, mix=True):
    a, m, uu, e, rho, pp, TT, ss, g = prim(z)
    S = np.sum(m * ss)
    if mix:
        w = m[1:] * Rgas[1:]; xx = w / w.sum()
        S += -np.sum(w * np.log(xx))
    return S


def rhs(z, rates, mix=True):
    kp, du, hh, nu = rates
    a, m, uu, e, rho, pp, TT, ss, g = prim(z)
    dz = np.zeros_like(z)
    dU = np.zeros((3, 3))
    w = m[1:] * Rgas[1:]; xx = w / w.sum()
    sig = np.array([0.0, *(-Rgas[1:] * np.log(xx))]) if mix else np.zeros(3)
    for k in range(3):
        for l in range(k + 1, 3):
            wkl = a[k] * a[l]
            # pressure, T-weighted work
            xi = kp * wkl * (pp[k] - pp[l]); pi = (TT[l] * pp[k] + TT[k] * pp[l]) / (TT[k] + TT[l])
            if k > 0: dz[k - 1] += xi
            if l > 0: dz[l - 1] -= xi
            dU[k, 2] -= pi * xi; dU[l, 2] += pi * xi
            # velocity
            F = du * wkl * (uu[l] - uu[k]); V = (TT[l] * uu[k] + TT[k] * uu[l]) / (TT[k] + TT[l])
            dU[k, 1] += F; dU[l, 1] -= F; dU[k, 2] += F * V; dU[l, 2] -= F * V
            # heat
            Q = hh * wkl * (TT[l] - TT[k]); dU[k, 2] += Q; dU[l, 2] -= Q
    # mass steam -> water, T-weighted interface enthalpy, T-weighted velocity
    k, l = 0, 1
    h = e + pp / rho
    eI = (TT[l] * h[k] + TT[k] * h[l]) / (TT[k] + TT[l]); UI = (TT[l] * uu[k] + TT[k] * uu[l]) / (TT[k] + TT[l])
    X = (eI + (UI - uu[k])**2 / 2 - g[k]) / TT[k] - (eI + (UI - uu[l])**2 / 2 - g[l]) / TT[l] + sig[k] - sig[l]
    G = nu * a[k] * a[l] * X
    dU[k] += G * np.array([1, UI, eI + UI**2 / 2]); dU[l] -= G * np.array([1, UI, eI + UI**2 / 2])
    dz[2:] = dU.reshape(-1)
    return dz


def make_state(alpha, rho, uu, pp):
    a = np.array([1 - alpha[0] - alpha[1], *alpha])
    e = (np.array(pp) + gam * pinf) / ((gam - 1) * np.array(rho)) + qq
    m = a * np.array(rho)
    U = np.stack([m, m * np.array(uu), m * (e + np.array(uu)**2 / 2)], axis=1)
    return np.concatenate([alpha, U.reshape(-1)])


def run(z0, rates, tend, dt, mix=True):
    z = z0.copy(); S_prev = entropy(z, mix); mono = True; pos = True
    inv0 = np.array([z[2] + z[5], z[8], z[3] + z[6] + z[9], z[4] + z[7] + z[10]])
    nsteps = int(tend / dt)
    for it in range(nsteps):
        k1 = rhs(z, rates, mix); k2 = rhs(z + dt / 2 * k1, rates, mix)
        k3 = rhs(z + dt / 2 * k2, rates, mix); k4 = rhs(z + dt * k3, rates, mix)
        z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        a = prim(z)[0]
        pos &= bool(np.all(a > 0) and np.all(z[2::3] > 0))
        S = entropy(z, mix)
        mono &= S >= S_prev - 1e-12 * abs(S)
        S_prev = S
    inv = np.array([z[2] + z[5], z[8], z[3] + z[6] + z[9], z[4] + z[7] + z[10]])
    return z, pos, mono, np.max(np.abs(inv - inv0) / (np.abs(inv0) + 1))


rates = (1e-7, 200.0, 2e5, 0.1)
# (a) bulk: water/steam/N2, all far from equilibrium
z0 = make_state([0.35, 0.15], [750.0, 45.0, 60.0], [1.0, 4.0, -2.0], [1.0e7, 1.1e7, 0.9e7])
z, pos, mono, cons = run(z0, rates, tend=300.0, dt=1e-2)
a, m, uu, e, rho, pp, TT, ss, g = prim(z)
R.check(pos and mono, "ODE (bulk): volume fractions and masses stay positive, total entropy (incl. mixing) non-decreasing")
R.check(cons < 1e-12, f"ODE (bulk): water mass, N2 mass, momentum, energy conserved (rel {cons:.1e})")
eq_p = np.ptp(pp) / pp.mean(); eq_u = np.ptp(uu) / (abs(uu).max() + 1); eq_T = np.ptp(TT) / TT.mean()
R.check(max(eq_p, eq_u, eq_T) < 1e-8, f"ODE (bulk): equilibrium p, u, T equal (rel spreads {eq_p:.1e}, {eq_u:.1e}, {eq_T:.1e})")
x2 = m[1] * Rgas[1] / (m[1] * Rgas[1] + m[2] * Rgas[2])
Tm, pm = TT.mean(), pp.mean()


def g_sg(k, P, Tt):
    rho_ = (P + pinf[k]) / ((gam[k] - 1) * cv[k] * Tt)
    e_ = (P + gam[k] * pinf[k]) / ((gam[k] - 1) * rho_) + qq[k]
    s_ = cv[k] * math.log((P + pinf[k]) / rho_**gam[k])
    return e_ + P / rho_ - Tt * s_


gib = abs(g_sg(0, pm, Tm) - g_sg(1, x2 * pm, Tm)) / (Rgas[1] * Tm)
gib_tot = abs(g_sg(0, pm, Tm) - g_sg(1, pm, Tm)) / (Rgas[1] * Tm)
R.check(gib < 1e-7 and gib_tot > 1e-2,
        f"ODE (bulk): Gibbs equilibrium is g_1(p,T) = g_2(x_2 p, T) (|.|/RT = {gib:.1e}), not g_1(p,T) = g_2(p,T) (|.|/RT = {gib_tot:.2f})")
amag = abs(a[1] / (a[1] + a[2]) - x2)
R.check(amag < 1e-8, f"ODE (bulk): Amagat split alpha_2/(alpha_2+alpha_3) = x_2 (err {amag:.1e})")
print(f"INFO bulk equilibrium: p = {pm:.6e} Pa, T = {Tm:.3f} K, x_steam = {x2:.4f}, alpha = {a}")

# (b) trace N2 (alpha_3 = 1e-10) and (c) trace steam in N2-rich gas (evaporation into dry gas)
for label, al, rh, up, pr in [("trace N2", [0.4, 1e-10], [750.0, 45.0, 60.0], [1.0, 3.0, -5.0], [1e7, 1.05e7, 0.8e7]),
                              ("trace steam", [1e-10, 0.4], [750.0, 45.0, 60.0], [1.0, 3.0, -1.0], [1e7, 0.8e7, 1.02e7])]:
    z0 = make_state(al, rh, up, pr)
    z, pos, mono, cons = run(z0, rates, tend=200.0, dt=1e-2)
    a, m, uu, e, rho, pp, TT, ss, g = prim(z)
    j = 2 if label == "trace N2" else 1
    slaved = max(abs(TT[j] - TT[0]) / TT[0], abs(pp[j] - pp[0]) / pp[0], abs(uu[j] - uu[0]) / (abs(uu[0]) + 1))
    R.check(pos and mono and cons < 1e-12,
            f"ODE ({label}): positivity, entropy monotone, conservation (rel {cons:.1e}); alpha_trace(end) = {a[j]:.2e}")
    R.check(slaved < 1e-6, f"ODE ({label}): trace phase p,u,T slaved to the carrier (max rel diff {slaved:.1e})")

R.finish()
