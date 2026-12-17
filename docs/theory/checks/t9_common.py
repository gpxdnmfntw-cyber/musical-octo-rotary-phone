"""Shared helpers for the T9 check scripts (not a check itself).

Reference implementation, in Python, of the closure set decided in
docs/theory/T9-closures.md (decisions T9-D1 .. T9-D9).  WP-CLOS (#92) implements
the same formulas in C++; the functions here are the reference it is compared with.

Water properties: IAPWS-IF97 basic equations from t3_common (regions 1, 2 and the
metastable-vapour equation), saturation line from region 4.  Transport properties
(viscosity, thermal conductivity, surface tension) from the PyPI package ``iapws``; the conductivity is the
full IAPWS R15-11 value including the critical enhancement lambda_2, computed from the IF97 phase data, as
``stdg::eos::transport`` does (ADR 0032 section 7, ADR 0075).  Friction factor: ``churchill_colebrook``, the
WP-FRIC default (D33).

Units: SI throughout.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t3_common as t3  # noqa: E402
from t3_common import Check  # noqa: E402,F401

try:
    from iapws import _iapws as _tr
except ImportError:  # pragma: no cover
    print("t9 checks need the PyPI package 'iapws' (pip install iapws)")
    raise

G0 = 9.80665            # m/s^2
PCRIT = t3.PC           # Pa
DELTA_FILM = 25.0e-6    # m, film breakdown thickness (TRACE value, read in [NUREG/IA-0522] eq. (5.16))
C_D_LEN = 2.0           # interfacial length scale in Laplace lengths (T9-D6, reported constant)
NU_INT = 2.0 * math.pi ** 2 / 3.0   # conduction-limited Nusselt number inside a sphere (Prop. 5.3)


# ---------------------------------------------------------------------------
# thermodynamics
# ---------------------------------------------------------------------------
def liq(p, T):
    """Liquid water (IF97 region 1; also used for superheated, metastable liquid)."""
    return t3.region1(p, T)


def vap(p, T):
    """Steam (IF97 region 2; extrapolated a few K below saturation)."""
    return t3.region2(p, T)


def tsat(p, T0=558.0):
    """Saturation temperature of the IF97 region-4 equation (Newton on p_sat(T) = p)."""
    T = float(T0)
    for _ in range(60):
        f = float(t3.psat(T)) - p
        d = (float(t3.psat(T + 1e-3)) - float(t3.psat(T - 1e-3))) / 2e-3
        dT = -f / d
        T += dT
        if abs(dT) < 1e-11:
            break
    return T


def ts2(p1, p2, T0=None):
    """Two-pressure saturation temperature: g1(p1, T) = g2(p2, T) (Definition 2.2).

    With p1 = p2 this is the saturation temperature of the pair (region 1, region 2),
    which differs from the region-4 value by the IF97 inconsistency (a few mK).
    """
    T = float(tsat(0.5 * (p1 + p2)) if T0 is None else T0)
    for _ in range(60):
        a, b = liq(p1, T), vap(p2, T)
        f = float(a["g"] - b["g"])
        d = -float(a["s"] - b["s"])
        dT = -f / d
        T += dT
        if abs(dT) < 1e-12:
            break
    return T


class _Phase:
    """Phase data for the critical enhancement lambda_2 of IAPWS R15-11, in the units of ``iapws``."""

    def __init__(self, props, mu):
        self.cp = float(props["cp"]) * 1e-3                         # kJ/(kg K)
        self.cp_cv = float(props["cp"]) / float(props["cv"])
        self.drhodP_T = 1e6 / float(props["dpdrho_T"])              # kg/m^3/MPa
        self.mu = mu                                                # Pa s


def transport(rho, T, props=None):
    """(viscosity [Pa s], thermal conductivity [W/m/K]) from IAPWS formulations.

    ``props`` is the IF97 state (dict of ``liq``/``vap``) at (rho, T).  With it the conductivity is the
    full R15-11 value lambda_0 lambda_1 + lambda_2, with the industrial reference zeta(T_R) of eq. (25), as
    in ``stdg::eos::transport`` (ADR 0032 section 7, ADR 0075).  Without it lambda_2 = 0 (comparison only).
    """
    mu = float(_tr._Viscosity(rho, T))
    fase = _Phase(props, mu) if props is not None else None
    return mu, float(_tr._ThCond(rho, T, fase))


def sigma(T):
    return float(_tr._Tension(T))


class Sat:
    """Saturation state of the (region 1, region 2) pair at pressure p, with transport properties."""

    def __init__(self, p):
        self.p = p
        self.T = ts2(p, p)
        L, V = liq(p, self.T), vap(p, self.T)
        self.rl, self.rg = float(L["rho"]), float(V["rho"])
        self.hl, self.hg = float(L["h"]), float(V["h"])
        self.hfg = self.hg - self.hl
        self.cpl, self.cpg = float(L["cp"]), float(V["cp"])
        self.mul, self.kl = transport(self.rl, self.T, L)
        self.mug, self.kg = transport(self.rg, self.T, V)
        self.prl = self.mul * self.cpl / self.kl
        self.prg = self.mug * self.cpg / self.kg
        self.sig = sigma(self.T)
        self.laplace = math.sqrt(self.sig / (G0 * (self.rl - self.rg)))


# ---------------------------------------------------------------------------
# single-phase building blocks (owned by WP-FRIC and WP-HS; churchill_colebrook is the WP-FRIC default (D33),
# churchill_darcy is Churchill 1977 as published, kept for comparison)
# ---------------------------------------------------------------------------
def churchill_darcy(Re, rel_rough=0.0):
    """Churchill friction factor, Darcy form (= 4 x the Fanning form printed in [NUREG/IA-0522] (5.3)-(5.5))."""
    Re = np.maximum(Re, 1e-300)
    A = (2.457 * np.log(1.0 / ((7.0 / Re) ** 0.9 + 0.27 * rel_rough))) ** 16
    B = (37530.0 / Re) ** 16
    return 8.0 * ((8.0 / Re) ** 12 + (A + B) ** -1.5) ** (1.0 / 12.0)


COLEBROOK_C = 3.71     # Colebrook constant as printed in Benavides-Munoz, Water 16 (2024) 2328 (D30, D33)


def colebrook_inverse_sqrt(Re, rel_rough=0.0):
    """x = 1/sqrt(f) of Colebrook, x + 2 log10(r/c + 2.51 x/Re) = 0, by monotone Newton in v = r/c + 2.51 x/Re
    from v = 1 (the scheme of stdg::euler::colebrook_inverse_sqrt)."""
    a, b, k = rel_rough / COLEBROOK_C, 2.51 / Re, 2.0 / math.log(10.0)
    h = lambda v: v - a + b * k * math.log(v)  # noqa: E731
    v = 1.0
    v -= h(v) / (1.0 + b * k / v)
    for _ in range(200):
        vn = v - h(v) / (1.0 + b * k / v)
        if not vn > v:
            break
        v = vn
    return -k * math.log(v)


def churchill_colebrook(Re, rel_rough=0.0):
    """WP-FRIC default friction factor (D33, Darcy): Churchill's interpolation with the exact Colebrook
    solution as turbulent asymptote, A_t = (8/f_C)^8 (stdg::euler::friction_phi, churchill_colebrook)."""
    Re = float(Re)
    if Re <= 0.0:
        return math.inf
    if (Re / 8.0) ** 12 * (Re / 37530.0) ** 24 <= 2.0 ** -54:
        return 64.0 / Re
    At = 8.0 ** 8 * colebrook_inverse_sqrt(Re, rel_rough) ** 16
    B = (37530.0 / Re) ** 16
    T = (Re / 8.0) ** 12 * (At + B) ** -1.5
    return 64.0 * (1.0 + T) ** (1.0 / 12.0) / Re


def nu_dittus_boelter(Re, Pr, n=0.4):
    return 0.023 * Re ** 0.8 * Pr ** n


def nu_gnielinski(Re, Pr):
    """Gnielinski with the Filonenko friction factor, as printed in [NUREG/IA-0522] (3.13)-(3.14)."""
    f2 = 0.5 * (1.58 * np.log(Re) - 3.28) ** -2          # Fanning f / 2
    return f2 * (Re - 1000.0) * Pr / (1.0 + 12.7 * np.sqrt(f2) * (Pr ** (2.0 / 3.0) - 1.0))


def nu_wall(Re, Pr):
    """Stand-in for the WP-HS single-phase Nusselt function (must be C^1 on Re >= 0).

    Cubic power mean of the laminar constant 4.36 and Dittus-Boelter; only used by the T9 checks.
    """
    return (4.36 ** 3 + nu_dittus_boelter(Re, Pr) ** 3) ** (1.0 / 3.0)


# ---------------------------------------------------------------------------
# nucleate boiling laws  q'' = B(p) * dT^m(p)   (T9-D3)
# ---------------------------------------------------------------------------
def nb_gorenflo(p):
    """Gorenflo pool boiling for water as used in TRACE ([NUREG/IA-0522] (3.18)-(3.23)).  Returns (B, m)."""
    pr = p / PCRIT
    FP = 1.73 * pr ** 0.27 + (6.1 + 0.68 / (1.0 - pr)) * pr ** 2
    n = 0.9 - 0.3 * pr ** 0.15
    h0, q0 = 5600.0, 20000.0
    m = 1.0 / (1.0 - n)
    B = (h0 * FP / q0 ** n) ** m
    return B, m


def nb_jens_lottes(p):
    """Jens-Lottes [JL51]: dT[F] = 60 (q/1e6 Btu/h/ft2)^(1/4) exp(-p[psia]/900), converted exactly to SI."""
    btu_hft2 = 3.15459074506          # W/m^2 per Btu/(h ft^2)
    psi = 6894.757293168
    c = 60.0 / 1.8                     # K
    return (math.exp(p / (900.0 * psi)) / c) ** 4 * 1.0e6 * btu_hft2, 4.0


def nb_thom(p):
    """Thom et al. [Thom65] (not read; SI form as quoted in secondary sources): dT = 22.65 q[MW/m2]^0.5 exp(-p[bar]/87)."""
    return 1.0e6 * (math.exp(p / 87.0e5) / 22.65) ** 2, 2.0


NB_LAWS = {"gorenflo": nb_gorenflo, "thom": nb_thom, "jens-lottes": nb_jens_lottes}


def q_nb(dT, p, law="gorenflo"):
    """Nucleate boiling flux [W/m^2] at wall superheat dT = Tw - Ts; zero for dT <= 0."""
    B, m = NB_LAWS[law](p)
    return B * np.maximum(dT, 0.0) ** m


def dq_nb(dT, p, law="gorenflo"):
    B, m = NB_LAWS[law](p)
    return m * B * np.maximum(dT, 0.0) ** (m - 1.0)


def h_forster_zuber(dT, sat: Sat):
    """Forster-Zuber pool-boiling coefficient as used by Chen ([Chen62] eq. (12), [NUREG/IA-0522] (3.43)); S = 1."""
    dp = float(t3.psat(sat.T + dT)) - sat.p
    return (0.00122 * sat.kl ** 0.79 * sat.cpl ** 0.45 * sat.rl ** 0.49
            / (sat.sig ** 0.5 * sat.mul ** 0.29 * sat.hfg ** 0.24 * sat.rg ** 0.24)
            * dT ** 0.24 * dp ** 0.75)


def chen_S(Re_tp):
    """Butterworth fit of Chen's suppression factor, as printed in [NUREG/IA-0522] (3.44); Re_tp in units of 1e4."""
    if Re_tp < 32.5:
        return 1.0 / (1.0 + 0.12 * Re_tp ** 1.14)
    if Re_tp < 70.0:
        return 1.0 / (1.0 + 0.42 * Re_tp ** 0.78)
    return 0.0797


def chen_F(inv_xtt):
    """Butterworth fit of Chen's F factor, [NUREG/IA-0522] (3.46)."""
    return 2.35 * (inv_xtt + 0.213) ** 0.736 if inv_xtt > 0.1 else 1.0


def h_chen(q, sat, G, x, Dh, suppression=True):
    """Chen correlation (Butterworth fits) for saturated boiling at wall flux q: returns (h, F, S)."""
    inv_xtt = (x / (1 - x)) ** 0.9 * (sat.rl / sat.rg) ** 0.5 * (sat.mug / sat.mul) ** 0.1
    F = chen_F(inv_xtt)
    Re_l = G * (1 - x) * Dh / sat.mul
    S = chen_S(1e-4 * Re_l * F ** 1.25) if suppression else 1.0
    h_mac = F * nu_dittus_boelter(Re_l, sat.prl) * sat.kl / Dh
    lo, hi = 1e-3, 80.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (S * h_forster_zuber(mid, sat) + h_mac) * mid < q else (lo, mid)
    return q / lo, F, S


# ---------------------------------------------------------------------------
# wall weights (T9-D1) and wall closures
# ---------------------------------------------------------------------------
def wall_weights(a1, Dh):
    """Wetted fraction w1 and dry-wall vapour weight w2 (Definition 3.1)."""
    a_dry = 4.0 * DELTA_FILM / Dh
    w1 = a1 / (a1 + a_dry)
    w2 = (1.0 - a1) * (1.0 - w1)
    return w1, w2


def wall_friction(a1, rho, u, mu, Dh, phi=1.0):
    """tau^w_k [N/m^3], k = 1, 2 (T9-D7): each phase carries the share of its own momentum flux."""
    al = (a1, 1.0 - a1)
    out = []
    for k in range(2):
        Re = rho[k] * abs(u[k]) * Dh / mu[k]
        f = churchill_colebrook(Re) if Re > 0 else 0.0
        out.append(-phi * f * al[k] * rho[k] * abs(u[k]) * u[k] / (2.0 * Dh))
    return out


def h_conv(rho, u, mu, k, Pr, Dh):
    """Single-phase coefficient evaluated with the phase velocity (liquid-acceleration form, T9-D2)."""
    Re = rho * abs(u) * Dh / mu
    return nu_wall(Re, Pr) * k / Dh


def onset_superheat(hc, Ts, sig, k1, hfg, rho2):
    """Davis-Anderson onset superheat for saturated liquid, delta = 8 sigma Ts h_c / (k1 h_fg rho2) (Def. 3.3)."""
    return 8.0 * sig * Ts * hc / (k1 * hfg * rho2)


def soft_plus(x, delta):
    """psi_delta(x) = x_+^2 / (x_+ + delta): C^1, 0 <= psi <= x_+, psi -> x - delta (Def. 3.3)."""
    xp = np.maximum(x, 0.0)
    return xp * xp / (xp + delta)


def wall_heat(Tw, T1, T2, Ts, hc1, hc2, w, B, m, delta):
    """Wall heat fluxes per unit wall area (Def. 3.3): (liquid sensible, vapour sensible, evaporation)."""
    w1, w2 = w
    psi = soft_plus(Tw - Ts, delta)
    q1 = w1 * hc1 * ((Tw - T1) - psi)
    q2 = w2 * hc2 * (Tw - T2)
    qe = w1 * (B * np.maximum(Tw - Ts, 0.0) ** m + hc1 * psi)
    return q1, q2, qe


# ---------------------------------------------------------------------------
# interphase closures
# ---------------------------------------------------------------------------
def drift_bundle(drho, rg, Dh):
    """Bestion drift velocity for rod bundles, C0 = 1 (formula read in [RELAP7] eq. (77); [Bes90] not read)."""
    return 0.188 * math.sqrt(G0 * drho * Dh / rg)


def drift_pipe(drho, rl, sig):
    """Ishii churn-turbulent drift velocity [Ishii77] (bubbles in liquid, continuous phase = liquid)."""
    return math.sqrt(2.0) * (sig * G0 * drho / rl ** 2) ** 0.25


def drift_drop(drho, rg, sig):
    """Ishii churn-turbulent drift velocity with the gas as continuous phase (drops in gas) [Ishii77]."""
    return math.sqrt(2.0) * (sig * G0 * drho / rg ** 2) ** 0.25


def drag_coeff(a2, rl, rg, sig, Dh, bundle=True):
    """C_i [kg/m^4] with force on the liquid F = C_i |u2-u1| (u2-u1)  (Definition 5.1, T9-D5)."""
    a1 = 1.0 - a2
    drho = rl - rg
    vg = drift_bundle(drho, rg, Dh) if bundle else drift_pipe(drho, rl, sig)
    vd = drift_drop(drho, rg, sig)
    return a1 * a2 * G0 * drho * (a1 ** 2 / vg ** 2 + a2 ** 2 / vd ** 2)


def drift_velocity_eff(a2, rl, rg, sig, Dh, bundle=True):
    """Vapour drift velocity (1 - alpha) u_r implied by drag_coeff in fully developed flow without wall shear."""
    a1 = 1.0 - a2
    drho = rl - rg
    vg = drift_bundle(drho, rg, Dh) if bundle else drift_pipe(drho, rl, sig)
    vd = drift_drop(drho, rg, sig)
    return a1 / math.sqrt(a1 ** 2 / vg ** 2 + a2 ** 2 / vd ** 2)


def void_drift_flux(jg, jl, rl, rg, sig, Dh, bundle=True, C0=1.0):
    """Solve alpha = jg / (C0 j + Vgj(alpha)) for the effective drift velocity (bisection)."""
    j = jg + jl
    lo, hi = 0.0, 1.0
    for _ in range(200):
        a = 0.5 * (lo + hi)
        f = a * (C0 * j + drift_velocity_eff(a, rl, rg, sig, Dh, bundle)) - jg
        lo, hi = (a, hi) if f < 0 else (lo, a)
    return 0.5 * (lo + hi)


def interphase_conductances(a2, ur, rho, mu, k, Pr, laplace, scale=1.0):
    """(H1, H2) [W/m^3/K]: liquid- and vapour-side conductances to the interface (Definition 5.2, T9-D6)."""
    a1 = 1.0 - a2
    d = C_D_LEN * laplace
    ai = 6.0 * a1 * a2 / d
    out = []
    for kk, (ac, ad) in enumerate(((a1, a2), (a2, a1))):
        Re = rho[kk] * abs(ur) * d / mu[kk]
        nu_ext = (16.0 + (0.36 * Pr[kk] ** (2.0 / 3.0) * Re) ** 2) ** 0.25
        nu = ac * nu_ext + ad * NU_INT
        out.append(scale * ai * nu * k[kk] / d)
    return out


def t2_rates_from_conductances(H1, H2, Ts, hfg_s):
    """Map (H1, H2) to the T2 processes: K^T, nu^G and the interface-enthalpy weight omega (Prop. 5.4).

    Ts is the two-pressure saturation temperature and hfg_s = h2(p2, Ts) - h1(p1, Ts).
    """
    Hs = H1 + H2
    KT = H1 * H2 / Hs
    nu = Hs * Ts ** 2 / hfg_s ** 2
    omega = H2 / Hs
    return KT, nu, omega


def xg_affinity(L, V, Ls, Vs, omega, u1=0.0, u2=0.0):
    """Affinity of the G process (mass into the liquid from the vapour), T2 eq. (4.4).

    Interface enthalpy e^I = omega h1s + (1 - omega) h2s (saturation enthalpies, T9 Prop. 5.4); interface
    velocity U temperature-weighted as recommended in T2 section 4.1.
    """
    T1, T2 = float(L["T"]), float(V["T"])
    eI = omega * float(Ls["h"]) + (1.0 - omega) * float(Vs["h"])
    U = (T2 * u1 + T1 * u2) / (T1 + T2)
    return ((eI + 0.5 * (U - u1) ** 2 - float(L["g"])) / T1
            - (eI + 0.5 * (U - u2) ** 2 - float(V["g"])) / T2)


if __name__ == "__main__":
    s = Sat(6.895e6)
    print("saturation at 6.895 MPa:", {k: round(v, 6) if isinstance(v, float) else v for k, v in vars(s).items()})
