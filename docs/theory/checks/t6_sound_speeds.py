"""T6 check (b), part 1: characteristic speeds of the two-phase Baer-Nunziato model with relaxation.

Seven-equation model (constant area, closure C1 of T2: u_I = u_liquid, p_I = p_vapour), q = (alpha_2, m_1, m_1u_1,
m_1E_1, m_2, m_2u_2, m_2E_2), stiffened-gas phases, relaxation processes P, U, T, G of T2 Def. 4.1 with constant
rate coefficients. Linearised about a saturated equilibrium state at rest:  dq_t + J dq_x = S_q dq, plane waves
exp(i(kx - wt)):  w = eig(k J + i S_q).
 S1  saturation state; Clausius-Clapeyron consistency of the toy EOS
 S2  eigenvalues of J (frozen characteristics): {0 (x3), +-c_1, +-c_2}
 S3  low-frequency phase speed for the relaxation levels {U}, {U,P}, {U,P,T}, {U,P,T,G} equals the
     thermodynamic speeds c_f, c_Wood, c_pT, c_HEM
 S4  high-frequency phase speeds return to the frozen c_1, c_2 for every level
 S5  subcharacteristic chain c_HEM < c_pT < c_Wood < c_f < max c_k over a range of void fractions and pressures
 S6  all modes damped for all wavenumbers; the phase speed is NOT monotone in frequency: between the equilibrium
     and frozen regimes there is an overdamped band without any propagating mode (numerical observation)
"""
import numpy as np
from t6_common import check, finish
import t6_twophase as tp


def prim2cons(al2, r1, u1, p1, r2, u2, p2):
    al1 = 1 - al2
    return np.array([al2, al1 * r1, al1 * r1 * u1, al1 * r1 * (tp.e_rp(0, r1, p1) + 0.5 * u1 * u1),
                     al2 * r2, al2 * r2 * u2, al2 * r2 * (tp.e_rp(1, r2, p2) + 0.5 * u2 * u2)])


def decode(q):
    al2 = q[0]
    al = (1 - al2, al2)
    out = []
    for k in range(2):
        m, mu, mE = q[1 + 3 * k], q[2 + 3 * k], q[3 + 3 * k]
        r = m / al[k]
        u = mu / m
        e = mE / m - 0.5 * u * u
        p = tp.p_re(k, r, e)
        T = tp.T_rp(k, r, p)
        out.append(dict(al=al[k], r=r, u=u, e=e, p=p, T=T, h=e + p / r, s=tp.s_pT(k, p, T), m=m))
    return out


def flux(q):
    a, b = decode(q)
    f = [0 * q[0]]
    for d in (a, b):
        f += [d["m"] * d["u"], d["m"] * d["u"] ** 2 + d["al"] * d["p"], d["al"] * d["u"] * (d["r"] * (d["e"] + 0.5 * d["u"] ** 2) + d["p"])]
    return np.array(f)


def Bmat(q):
    """nonconservative matrix, closure C1 (T2 9.4 with A=1): only the alpha_2 column is non-zero"""
    a, b = decode(np.asarray(q, float))
    uI, p2 = a["u"], b["p"]
    B = np.zeros((7, 7))
    B[0, 0] = uI
    B[2, 0], B[3, 0] = p2, uI * p2          # liquid: -Pi_12 = +p_2
    B[5, 0], B[6, 0] = -p2, -uI * p2        # vapour: -Pi_22 = -p_2
    return B


def source(q, K):
    """T2 Def. 4.1, pair (k,l)=(2,1), temperature-weighted interface values, constant coefficients K=(KP,KU,KT,KG)"""
    a, b = decode(q)
    w1, w2 = b["T"] / (a["T"] + b["T"]), a["T"] / (a["T"] + b["T"])     # weights of phase 1 / phase 2 values
    pi_, V = w1 * a["p"] + w2 * b["p"], w1 * a["u"] + w2 * b["u"]
    eI = w1 * a["h"] + w2 * b["h"]
    xi = K[0] * (b["p"] - a["p"])
    f = K[1] * (a["u"] - b["u"])
    Q = K[2] * (a["T"] - b["T"])
    g1, g2 = a["h"] - a["T"] * a["s"], b["h"] - b["T"] * b["s"]
    X = (eI + 0.5 * (V - b["u"]) ** 2 - g2) / b["T"] - (eI + 0.5 * (V - a["u"]) ** 2 - g1) / a["T"]
    G = K[3] * X
    S2 = np.array([G, f + V * G, -pi_ * xi + V * f + Q + (eI + 0.5 * V * V) * G])
    return np.concatenate([[xi], -S2, S2])


def jac(fun, q):
    J = np.empty((7, 7))
    for j in range(7):
        dq = np.zeros(7, complex)
        dq[j] = 1e-30j * max(1.0, abs(q[j]))
        J[:, j] = np.imag(fun(q + dq)) / np.imag(dq[j])
    return J


def phase_speeds(J, Sq, k):
    """phase speeds Re(w)/k and decay rates -Im(w) of the plane-wave modes; state scaling for conditioning"""
    w = np.linalg.eigvals(k * J + 1j * Sq)
    return np.real(w) / k, -np.imag(w)


p0 = 1.0e6
T0 = float(np.real(tp.Tsat(p0)))
dTdp_num = tp.cstep(lambda x: tp.Tsat(x, T0), p0)
v = [1 / tp.rho_pT(k, p0, T0) for k in range(2)]
s = [tp.s_pT(k, p0, T0) for k in range(2)]
check("S1 saturation state of the toy EOS at 1 MPa; Clausius-Clapeyron dT/dp = (v_g-v_l)/(s_g-s_l)",
      abs(dTdp_num - (v[1] - v[0]) / (s[1] - s[0])) < 1e-10 * dTdp_num and 400 < T0 < 500,
      "T_sat = %.2f K, rho_l = %.1f, rho_g = %.3f kg/m3, h_lg = %.0f kJ/kg" % (T0, 1 / v[0], 1 / v[1], T0 * (s[1] - s[0]) / 1e3))

al2 = 0.5
r1, r2 = tp.rho_pT(0, p0, T0), tp.rho_pT(1, p0, T0)
q0 = prim2cons(al2, r1, 0.0, p0, r2, 0.0, p0)
c1, c2 = np.sqrt(tp.c2_rp(0, r1, p0)), np.sqrt(tp.c2_rp(1, r2, p0))
Dq = np.abs(q0) + np.array([0, 0, r1 * c1, 0, 0, r2 * c2, 0])     # state scaling (similarity transform)
J = jac(flux, q0) + Bmat(q0)
Js = J * Dq[None, :] / Dq[:, None]
ev = np.sort(np.real(np.linalg.eigvals(Js)))
ref = np.sort([0, 0, 0, c1, -c1, c2, -c2])
check("S2 eigenvalues of the frozen BN Jacobian at rest: {0,0,0,+-c_1,+-c_2}", np.max(np.abs(ev - ref)) < 1e-6 * c1,
      "c_liq = %.1f, c_vap = %.1f m/s" % (c1, c2))

rho = (1 - al2) * r1 + al2 * r2
Y = al2 * r2 / rho
thermo = dict(U=tp.c_frozen_u(p0, T0, al2), UP=tp.c_wood(p0, T0, al2), UPT=tp.c_pT(p0, T0, Y), UPTG=tp.c_hem(p0, Y))
# rate coefficients chosen so that every active process has a relaxation rate of order 1e6 1/s
Kon = np.array([1e6 / (r1 * c1 ** 2 / (1 - al2) + r2 * c2 ** 2 / al2), 1e6 * al2 * r2, 1e6 * al2 * r2 * tp.PH[1]["cv"], 1e6 * al2 * r2 * T0 / c2 ** 2])
levels = dict(U=[0, 1, 0, 0], UP=[1, 1, 0, 0], UPT=[1, 1, 1, 0], UPTG=[1, 1, 1, 1])
rows = []
ok3 = ok4 = True
for name, mask in levels.items():
    Sq = jac(lambda q: source(q, Kon * np.array(mask)), q0) * Dq[None, :] / Dq[:, None]
    rates = -np.real(np.linalg.eigvals(Sq))
    rmin = np.min(rates[rates > 1e-3 * np.max(rates)])
    ph, dec = phase_speeds(Js, Sq, 1e-5 * rmin / c1)
    c_low = np.max(ph[dec < 1e-3 * rmin])
    ph, dec = phase_speeds(Js, Sq, 1e6 * np.max(rates) / c2)
    hi = np.sort(ph)[-2:]
    ok3 &= abs(c_low - thermo[name]) < 1e-5 * thermo[name]
    ok4 &= abs(hi[1] - c1) < 1e-4 * c1 and abs(hi[0] - c2) < 1e-4 * c2
    ok3 &= np.all(rates > -1e-6 * np.max(rates))
    rows.append("%s: %.3f (thermo %.3f; rates %.1e..%.1e 1/s)" % (name, c_low, thermo[name], rmin, np.max(rates)))
check("S3 low-frequency sound speed of the relaxed BN system = thermodynamic equilibrium speed, 4 levels; S_q has no growing mode",
      ok3, "alpha=0.5, 1 MPa [m/s]: " + "; ".join(rows))
check("S4 high-frequency phase speeds return to the frozen phasic speeds c_1, c_2 at every level", ok4)

ok = True
tab = []
for p in (0.2e6, 1e6, 7e6):
    T = float(np.real(tp.Tsat(p)))
    for a in (1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 0.9999):
        r, al, rho_, Y_ = tp.mixture(p, T, a)
        ck = [np.sqrt(tp.c2_rp(k, r[k], p)) for k in range(2)]
        ch = [tp.c_hem(p, Y_), tp.c_pT(p, T, Y_), tp.c_wood(p, T, a), tp.c_frozen_u(p, T, a), max(ck)]
        ok &= all(ch[i] < ch[i + 1] for i in range(4))
        if p == 1e6 and a in (1e-4, 0.5, 0.9999):
            tab.append("alpha=%g: HEM %.2f, pT %.1f, Wood %.1f, c_f %.1f" % (a, ch[0], ch[1], ch[2], ch[3]))
check("S5 subcharacteristic chain c_HEM < c_pT < c_Wood < c_f < max c_k (3 pressures x 7 void fractions)", ok, "1 MPa: " + " | ".join(tab))

Sq = jac(lambda q: source(q, Kon), q0) * Dq[None, :] / Dq[:, None]
ks = np.logspace(-4, 4, 161) * 1e6 / c1
cph, mindec = [], []
for k in ks:
    ph, dec = phase_speeds(Js, Sq, k)
    cph.append(np.max(ph))                            # fastest right-running mode
    mindec.append(np.min(dec))
cph, mindec = np.array(cph), np.array(mindec)
band = ks[cph < 0.01 * thermo["UPTG"]] * c1 / 1e6
check("S6 all plane-wave modes are damped or neutral for every wavenumber (linear stability of the relaxed system)",
      np.min(mindec) > -1e-6 * 1e6, "min decay rate %.1e 1/s over 161 wavenumbers" % np.min(mindec))
check("S6 dispersion: c -> c_HEM (k->0), c -> c_liq (k->inf); NOT monotone: an overdamped band without propagating mode exists",
      abs(cph[0] - thermo["UPTG"]) < 1e-3 * thermo["UPTG"] and abs(cph[-1] - c1) < 1e-3 * c1 and len(band) > 0 and np.min(np.diff(cph)) < 0,
      "c(k): %.2f -> %.1f m/s; no propagating mode for k*c_liq/rate in [%.3g, %.3g] (rate = 1e6 1/s)" % (cph[0], cph[-1], band.min(), band.max()))
finish()
