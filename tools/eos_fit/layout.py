# SPDX-License-Identifier: MIT
"""Claimed domains, patch layout and fitting of the IF97 surrogate tables.

The layout, domain definitions, extension lengths and blend bands are those of T3 (branch
claude/t3-if97-surrogates, D2.5, D9.4, D10.1, section 11.4); the IF97 data come from the merged
C++ reference implementation through tools/if97/if97_eval (if97src.py).

Liquid chain (blend coordinate z = e (A) or T (B)):  L1a | L1b | R3L
Vapour chain (blend coordinate ln rho):              V2a | V2b | R3V
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import chebyshev as C

import cheb
import if97src as S
from model import ORDER, Patch, Phase, R

TC, RHOC = S.Tc, S.rhoc
P_HI = 25e6                         # upper pressure of the liquid domain (ruling 5: >= 21 MPa)
T_TOP1 = 623.15                     # region 1 / region 3 boundary
T_L_SPLIT = (430.0, 460.0)          # blend band of the two region-1 patches
T_BL = (605.0, T_TOP1)              # region-1 -> region-3 transition band (liquid)
T3_LO, T3_HI = 596.0, 652.0         # temperature range of the region-3 patches
RHO3_V, RHO3_L = (95.0, 400.0), (250.0, 700.0)
RHO_V_LO = 0.004                    # lowest vapour density (rho''(273.16 K) = 0.00485)
RHO_V_SPLIT = (3.0, 6.0)
RHO_BL = (100.0, 125.0)             # region-2 -> region-3 transition band (vapour)
T_V_HI = 700.0
T3V_HI = T_V_HI + 0.3              # R3V reaches the top of the vapour domain (+ DT_MARGIN): review of #72 B3
N1_R3 = 1.0658070028513             # coefficient of ln(delta) in the region-3 equation
CURVE_DEG = dict(L=10, V=6, R=12)
DP_MARGIN, DT_MARGIN = 0.1e6, 0.3
DMAX = dict(L=(4.0, 0.25), V=(1.0, 0.25), R=(1.0, 0.25))   # declared extension lengths (X, u)
FIT_WINDOW = 1.03                   # boundary-curve least-squares window |u| <= FIT_WINDOW (geometry)
THETA_GATE = 0.5                    # build-time theta of T3 P10.3 (du halved until it holds)

# Smallest degrees in {8, 12, ..., 36} meeting every row of the T3 tolerance table (T3 section 11.4).
DEGREES = dict(A=dict(L1a=12, L1b=16, R3L=16, V2a=32, V2b=24, R3V=16),
               B=dict(L1a=12, L1b=20, R3L=12, V2a=28, V2b=20, R3V=12))
PATCHES = ("L1a", "L1b", "R3L", "V2a", "V2b", "R3V")
SOURCE = dict(L1a="1", L1b="1", R3L="3", V2a="2", V2b="2", R3V="3")


def p_lo_liquid(T):
    """Lower pressure limit of the liquid domain (T3 D2.5 superheat window)."""
    T = np.asarray(T, float)
    return S.psat(T) - 4e6 * np.tanh((TC - T) / 60.0)


def subcooling(Ts):
    """Admissible vapour subcooling at saturation temperature Ts (T3 D2.5)."""
    return 10.0 * np.tanh((TC - np.asarray(Ts, float)) / 40.0)


def e_of_T_liquid(T):
    """(A): the e-value that replaces the temperature T as a patch or band limit."""
    if T <= 273.16:
        return -1.5e3
    if T >= T_TOP1:
        return float(S.region_pT("1", [P_HI], [T])["e"][0])
    return float(S.region_pT("1", [float(p_lo_liquid([T])[0])], [T])["e"][0])


def _fit(u, t, deg, outward):
    """Boundary curve: least-squares Chebyshev fit (geometry only, not table data from IF97
    samples), shifted outward by its largest residual so that the patch contains the curve
    (T3 R8.3)."""
    m = np.abs(u) <= FIT_WINDOW
    c = C.chebfit(u[m], t[m], deg)
    m = np.abs(u) <= 1.0
    c[0] += outward * max(float(np.max(outward * (t[m] - C.chebval(u[m], c)))), 0.0)
    return c


def _patch(name, kind, dens, shear, lo, hi, a, w, carried, dmax, source=None):
    P = Patch(name=name, source=source or SOURCE[name], dens=dens, shear=shear, u0=0.5 * (lo + hi), hu=0.5 * (hi - lo),
              a=np.asarray(a, float), w=np.asarray(w, float), carried=float(carried), dX=dmax[0], du=dmax[1])
    uu = np.linspace(-1, 1, 4001)
    if not np.min(C.chebval(uu, P.w)) > 0:
        raise RuntimeError(f"{name}: band half-width not positive")
    P.build_curve_extensions(THETA_GATE)
    return P


def liquid_patch(kind, name, T_lo, T_hi, source=None):
    Ts = np.linspace(T_lo - 12.0, T_hi + 12.0, 600)
    lo = S.region_pT("1", p_lo_liquid(Ts) - DP_MARGIN, Ts)
    hi = S.region_pT("1", np.full_like(Ts, P_HI + DP_MARGIN), Ts)
    if kind == "B":
        z_lo, z_hi, zl, zh = (T_lo - DT_MARGIN if T_lo <= 273.16 else T_lo), T_hi, Ts, Ts
    else:
        z_lo, z_hi, zl, zh = e_of_T_liquid(T_lo), e_of_T_liquid(T_hi), lo["e"], hi["e"]
    sc = lambda z: (z - 0.5 * (z_lo + z_hi)) / (0.5 * (z_hi - z_lo))
    ql = _fit(sc(zl), np.log(lo["rho"]), CURVE_DEG["L"], -1)
    qh = _fit(sc(zh), np.log(hi["rho"]), CURVE_DEG["L"], +1)
    return _patch(name, kind, "log", "d", z_lo, z_hi, 0.5 * (ql + qh), 0.5 * (qh - ql), 0.0, DMAX["L"], source)


_VLOW = {}


def _vapour_low_curve(margin):
    if margin not in _VLOW:
        Ts = np.linspace(258.0, 642.0, 1200)
        _VLOW[margin] = (Ts, S.region_pT("2", S.psat(Ts), Ts - subcooling(Ts) - margin))
    return _VLOW[margin]


def vapour_T_low(rho):
    """Claimed lower temperature limit of the vapour domain at density rho."""
    _, lo = _vapour_low_curve(0.0)
    return np.interp(np.log(rho), np.log(lo["rho"]), lo["T"])


def vapour_patch(kind, name, rho_lo, rho_hi):
    Ts, lo = _vapour_low_curve(DT_MARGIN)
    q = np.log(lo["rho"])
    q_lo, q_hi = np.log(rho_lo), np.log(rho_hi)
    sc = lambda qq: (qq - 0.5 * (q_lo + q_hi)) / (0.5 * (q_hi - q_lo))
    if kind == "B":
        zl = _fit(sc(q), lo["T"], CURVE_DEG["V"], -1)
        zh = np.zeros_like(zl)
        zh[0] = T_V_HI + DT_MARGIN
    else:
        zl = _fit(sc(q), lo["e"], CURVE_DEG["V"], -1)
        qq = np.linspace(q_lo - 0.1, q_hi + 0.1, 400)
        top = S.region_rhoT("2", np.exp(qq), np.full_like(qq, T_V_HI + DT_MARGIN))
        zh = _fit(sc(qq), top["e"], CURVE_DEG["V"], +1)
    return _patch(name, kind, "log", "z", q_lo, q_hi, 0.5 * (zl + zh), 0.5 * (zh - zl), 1.0, DMAX["V"])


def region3_patch(kind, name, rho_lo, rho_hi, T_lo=T3_LO, T_hi=T3_HI):
    if kind == "B":
        a, w = [0.5 * (T_lo + T_hi)], [0.5 * (T_hi - T_lo)]
    else:
        rr = np.linspace(rho_lo - 10, rho_hi + 10, 500)
        sc = (rr - 0.5 * (rho_lo + rho_hi)) / (0.5 * (rho_hi - rho_lo))
        el = _fit(sc, S.region_rhoT("3", rr, np.full_like(rr, T_lo))["e"], CURVE_DEG["R"], -1)
        eh = _fit(sc, S.region_rhoT("3", rr, np.full_like(rr, T_hi))["e"], CURVE_DEG["R"], +1)
        a, w = 0.5 * (el + eh), 0.5 * (eh - el)
    return _patch(name, kind, "lin", "z", rho_lo, rho_hi, a, w, N1_R3, DMAX["R"])


def make_patch(name, kind):
    if name == "L1a":
        return liquid_patch(kind, name, 273.16, T_L_SPLIT[1])
    if name == "L1b":
        return liquid_patch(kind, name, T_L_SPLIT[0], T_TOP1)
    if name == "R3L":
        return region3_patch(kind, name, *RHO3_L)
    if name == "V2a":
        return vapour_patch(kind, name, 0.98 * RHO_V_LO, RHO_V_SPLIT[1])
    if name == "V2b":
        return vapour_patch(kind, name, RHO_V_SPLIT[0], RHO_BL[1])
    if name == "R3V":
        return region3_patch(kind, name, *RHO3_V, T_hi=T3V_HI)
    raise KeyError(name)


def reference(src, kind, rho, z):
    """Exact IF97 state of equation src at (rho, z), z = e (A) or T (B)."""
    rho, z = np.broadcast_arrays(np.asarray(rho, float), np.asarray(z, float))
    if kind == "B":
        return S.region_rhoT(src, rho.ravel(), z.ravel())
    return S.region_rhoe(src, rho.ravel(), z.ravel())


def fit_patch(P: Patch, kind: str, n: int) -> dict:
    """Interpolate the patch function at the (n+1)^2 tensor CGL nodes (DCT-I) and build the
    extension pieces. Returns node diagnostics (IF97 validity counts)."""
    x = cheb.cgl(n)
    X, U = np.meshgrid(x, x, indexing="ij")
    rho, z = P.to_phys(X, U)
    st = reference(P.source, kind, rho, z)
    if kind == "A":
        F = st["s"] + P.carried * R * np.log(st["rho"])
    else:
        F = st["f"] - P.carried * R * z.ravel() * np.log(st["rho"])
    if not np.all(np.isfinite(F)):
        raise RuntimeError(f"{P.name}: non-finite IF97 values at fitting nodes")
    P.c = cheb.interp2(F.reshape(X.shape))
    P.build_pieces()
    vals, counts = np.unique(st["validity"], return_counts=True)
    return {"nodes": int(F.size), "validity": dict(zip(vals.tolist(), counts.tolist()))}


def liquid_bands(kind):
    f = (lambda T: T) if kind == "B" else e_of_T_liquid
    return [(f(T_L_SPLIT[0]), f(T_L_SPLIT[1])), (f(T_BL[0]), f(T_BL[1]))]


def vapour_bands():
    return [tuple(np.log(RHO_V_SPLIT)), tuple(np.log(RHO_BL))]


def build(kind: str, degrees: dict, log=print):
    """Both phase tables of one candidate. Returns (phases, node diagnostics)."""
    P, diag = {}, {}
    for name in PATCHES:
        P[name] = make_patch(name, kind)
        diag[name] = fit_patch(P[name], kind, degrees[name])
        log(f"  [{kind}] {name}: N = {degrees[name]}, du = {P[name].du:g}, nodes {diag[name]}")
    w = cheb.weight_array(ORDER)
    liq = Phase("liquid", kind, "z", [P["L1a"], P["L1b"], P["R3L"]], liquid_bands(kind), w)
    vap = Phase("vapour", kind, "lnrho", [P["V2a"], P["V2b"], P["R3V"]], vapour_bands(), w)
    return [liq, vap], diag


SOURCES_TEXT = ("liquid: L1a IF97 region 1 (273.16-460 K), L1b region 1 (430-623.15 K), R3L region 3 "
                "(rho 250-700 kg/m3, 596-652 K); bands T 430-460 K and 605-623.15 K (A: same T in e "
                "along p_lo(T)/25 MPa); vapour: V2a, V2b region 2 basic equation (eq. 15), R3V region 3 "
                "(rho 95-400 kg/m3, 596-700.3 K, eq. 3 extrapolated below B23 above 650 K so that the band 100-125 kg/m3 "
                "is in_table up to 700 K); bands rho 3-6 and 100-125 kg/m3; eq. 18 not used")
DOMAIN_TEXT = {
    "liquid": ("273.16 <= T <= 623.15 K (region 1) and 623.15-650 K (region 3, rho >= rho_c, "
               "(dp/drho)_T > 0), p_lo(T) <= p <= 25 MPa, p_lo(T) = p_sat(T) - 4 MPa tanh((T_c - T)/60 K)"),
    "vapour": ("0.004 <= rho <= 100 kg/m3 (eq. 15), T_low(rho) <= T <= 700 K with subcooling "
               "10 K tanh((T_c - T_sat)/40 K) below saturation; transition band 100-125 kg/m3 at the same T "
               "range (blend of eq. 15 and eq. 3, in_table, accuracy = inter-equation mismatch, build_report); "
               "region 3 vapour side 125 <= rho <= rho_c, 623.15-650 K, (dp/drho)_T > 0"),
}
