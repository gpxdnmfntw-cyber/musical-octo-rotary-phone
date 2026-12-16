"""Two-phase water/steam toy thermodynamics for the T6 critical-flow checks.

Stiffened-gas phases (form of Le Metayer, Massoni & Saurel 2004; the parameter values are ILLUSTRATIVE,
they are not IAPWS-IF97 and are used only to exercise formulas):
   e = (p + gam*pinf)/((gam-1) rho) + q,   T = (p+pinf)/((gam-1) cv rho),   h = gam cv T + q,
   s = cv ln(T^gam/(p+pinf)^(gam-1)) + q',  g = h - T s,   c^2 = gam (p+pinf)/rho.
All functions accept complex arguments (complex-step derivatives)."""
import numpy as np

LIQ = dict(gam=2.35, pinf=1.0e9, cv=1816.0, q=-1167.0e3, qp=0.0)
VAP = dict(gam=1.43, pinf=0.0, cv=1040.0, q=2030.0e3, qp=-23.4e3)
PH = (LIQ, VAP)


def rho_pT(k, p, T):
    f = PH[k]
    return (p + f["pinf"]) / ((f["gam"] - 1) * f["cv"] * T)


def T_rp(k, rho, p):
    f = PH[k]
    return (p + f["pinf"]) / ((f["gam"] - 1) * f["cv"] * rho)


def e_rp(k, rho, p):
    f = PH[k]
    return (p + f["gam"] * f["pinf"]) / ((f["gam"] - 1) * rho) + f["q"]


def p_re(k, rho, e):
    f = PH[k]
    return (f["gam"] - 1) * rho * (e - f["q"]) - f["gam"] * f["pinf"]


def h_pT(k, p, T):
    f = PH[k]
    return f["gam"] * f["cv"] * T + f["q"]


def s_pT(k, p, T):
    f = PH[k]
    return f["cv"] * np.log(T ** f["gam"] / (p + f["pinf"]) ** (f["gam"] - 1)) + f["qp"]


def g_pT(k, p, T):
    return h_pT(k, p, T) - T * s_pT(k, p, T)


def c2_rp(k, rho, p):
    f = PH[k]
    return f["gam"] * (p + f["pinf"]) / rho


def cp(k):
    return PH[k]["gam"] * PH[k]["cv"]


def Tsat(p, T0=450.0):
    """solve g_liq(p,T) = g_vap(p,T) (Newton, complex-safe in p)"""
    T = T0 + 0 * p
    for _ in range(60):
        f = g_pT(0, p, T) - g_pT(1, p, T)
        df = -(s_pT(0, p, T) - s_pT(1, p, T))
        T = T - f / df
    return T


def cstep(f, x, h=1e-30):
    return np.imag(f(x + 1j * h)) / h


# ------------------------------------------------------------------ mixture sound speeds (thermodynamic definitions)
def mixture(p, T, a2):
    """densities, mixture density, vapour mass fraction for void fraction a2 at common (p,T)"""
    r = np.array([rho_pT(0, p, T), rho_pT(1, p, T)])
    al = np.array([1 - a2, a2])
    rho = np.sum(al * r)
    return r, al, rho, al[1] * r[1] / rho


def c_frozen_u(p, T, a2):
    """velocity-relaxed, pressure-nonequilibrium: rho c_f^2 = sum alpha_k rho_k c_k^2"""
    r, al, rho, Y = mixture(p, T, a2)
    return np.sqrt(sum(al[k] * r[k] * c2_rp(k, r[k], p) for k in range(2)) / rho)


def c_wood(p, T, a2):
    r, al, rho, Y = mixture(p, T, a2)
    return np.sqrt(1.0 / (rho * sum(al[k] / (r[k] * c2_rp(k, r[k], p)) for k in range(2))))


def c_pT(p, T, Y):
    """p,T-equilibrium, frozen composition: c^2 = -v^2 (dp/dv)_{s,Y}; derivatives by complex step"""
    Yk = (1 - Y, Y)
    v = lambda p_, T_: sum(Yk[k] / rho_pT(k, p_, T_) for k in range(2))
    s = lambda p_, T_: sum(Yk[k] * s_pT(k, p_, T_) for k in range(2))
    vp, vT = cstep(lambda x: v(x, T), p), cstep(lambda x: v(p, x), T)
    sp, sT = cstep(lambda x: s(x, T), p), cstep(lambda x: s(p, x), T)
    return np.sqrt(-v(p, T) ** 2 / (vp - vT * sp / sT))


def c_hem(p, Y):
    """full equilibrium on the saturation line: T=Tsat(p), composition follows; c^2 = -v^2 (dp/dv)_s"""
    T = np.real(Tsat(p))
    vk = lambda k, p_: 1.0 / rho_pT(k, p_, Tsat(p_, T))
    sk = lambda k, p_: s_pT(k, p_, Tsat(p_, T))
    v = [np.real(vk(k, p)) for k in range(2)]
    s = [np.real(sk(k, p)) for k in range(2)]
    dv = [cstep(lambda x: vk(k, x), p) for k in range(2)]
    ds = [cstep(lambda x: sk(k, x), p) for k in range(2)]
    dY = -(Y * ds[1] + (1 - Y) * ds[0]) / (s[1] - s[0])
    dvdp = Y * dv[1] + (1 - Y) * dv[0] + (v[1] - v[0]) * dY
    vm = Y * v[1] + (1 - Y) * v[0]
    return np.sqrt(-vm ** 2 / dvdp)
