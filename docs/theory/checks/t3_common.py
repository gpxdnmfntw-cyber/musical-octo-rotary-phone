"""Shared helpers for the T3 check scripts (not a check itself).

* Vectorised SI-unit implementation of the IAPWS-IF97 basic equations
  (regions 1, 2, 2-metastable, 3, saturation pressure).  Coefficient tables
  are read from the PyPI package ``iapws``; formulas are implemented here and
  verified in ``t3_if97_evaluator.py`` against the release's computer-program
  verification values and against the package's own functions.
* Inversions (rho, e) -> (p, T) and (rho, T) -> p for the Gibbs regions 1, 2, 2m.
* Minimal tensor-product Chebyshev interpolation / differentiation utilities.

Units: SI throughout (Pa, K, kg/m^3, J/kg, J/(kg K)).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from numpy.polynomial import chebyshev as C

warnings.filterwarnings("ignore", category=RuntimeWarning)

from iapws import iapws97 as _m  # noqa: E402

_K = _m.Const

R = 461.526          # J/(kg K), IF97 specific gas constant
TC = 647.096         # K
PC = 22.064e6        # Pa
RHOC = 322.0         # kg/m^3


class Check:
    """Tiny PASS/FAIL bookkeeping; exit code nonzero if anything failed."""

    def __init__(self, name: str):
        self.name = name
        self.failed = 0
        self.count = 0
        print(f"== {name} ==")

    def ok(self, cond, msg: str) -> bool:
        self.count += 1
        cond = bool(cond)
        if not cond:
            self.failed += 1
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
        return cond

    def finish(self) -> None:
        if self.failed:
            print(f"FAIL: {self.name}: {self.failed}/{self.count} checks failed")
            raise SystemExit(1)
        print(f"PASS: {self.name}: {self.count} checks")


# --------------------------------------------------------------------------
# IF97 basic equations, vectorised, SI units, NO range checks and NO clamping.
#
# Only the coefficient tables are taken from the ``iapws`` package; the
# formulas are implemented here.  (The package's own region functions clamp
# negative pressures to the triple-point pressure, which makes them unusable
# for the superheated-liquid study.)  t3_if97_evaluator.py verifies this
# implementation against the release's verification values and against the
# package's functions.
# --------------------------------------------------------------------------

def _gibbs_pack(T, p, pstar, tau, g, gp, gpp, gt, gtt, gpt):
    v = R * T / pstar * gp
    s = R * (tau * gt - g)
    h = R * T * tau * gt
    cp = -R * tau ** 2 * gtt
    cv = R * (-tau ** 2 * gtt + (gp - tau * gpt) ** 2 / gpp)
    alpha = (1.0 - tau * gpt / gp) / T
    kT = -gpp / (gp * pstar)
    out = dict(T=T, p=p, v=v, rho=1.0 / v, h=h, e=h - p * v, s=s, cp=cp, cv=cv,
               alpha=alpha, kT=kT, g=h - T * s)
    out["f"] = out["e"] - T * s
    out["dpdT_rho"] = alpha / kT
    out["dpdrho_T"] = v / kT
    out["c2"] = out["dpdrho_T"] + T * out["dpdT_rho"] ** 2 * v * v / cv
    return out


def _sum(n, a, I, b, J):
    return np.sum(n * a[..., None] ** I * b[..., None] ** J, axis=-1)


def region1(p, T) -> dict:
    """Region-1 basic equation g(p, T) (release eq. 7)."""
    p, T = np.broadcast_arrays(np.asarray(p, float), np.asarray(T, float))
    pstar = 16.53e6
    tau = 1386.0 / T
    a = 7.1 - p / pstar
    b = tau - 1.222
    n, I, J = _K.Region1_n, _K.Region1_Li, _K.Region1_Lj
    g = _sum(n, a, I, b, J)
    gp = -_sum(n * I, a, I - 1, b, J)
    gpp = _sum(n * I * (I - 1), a, I - 2, b, J)
    gt = _sum(n * J, a, I, b, J - 1)
    gtt = _sum(n * J * (J - 1), a, I, b, J - 2)
    gpt = -_sum(n * I * J, a, I - 1, b, J - 1)
    return _gibbs_pack(T, p, pstar, tau, g, gp, gpp, gt, gtt, gpt)


def _region2(p, T, meta: bool) -> dict:
    p, T = np.broadcast_arrays(np.asarray(p, float), np.asarray(T, float))
    pstar = 1.0e6
    pi = p / pstar
    tau = 540.0 / T
    b = tau - 0.5
    if meta:
        n, I, J = _K.Region2_nr_m, _K.Region2_Ir_m, _K.Region2_Jr_m
        no = _K.Region2_cp0_no_meta
    else:
        n, I, J = _K.Region2_n, _K.Region2_Li, _K.Region2_Lj
        no = _K.Region2_cp0_no
    Jo = _K.Region2_cp0_Jo
    t = tau[..., None]
    g = np.log(pi) + np.sum(no * t ** Jo, axis=-1) + _sum(n, pi, I, b, J)
    gp = 1.0 / pi + _sum(n * I, pi, I - 1, b, J)
    gpp = -1.0 / pi ** 2 + _sum(n * I * (I - 1), pi, I - 2, b, J)
    gt = np.sum(no * Jo * t ** (Jo - 1), axis=-1) + _sum(n * J, pi, I, b, J - 1)
    gtt = np.sum(no * Jo * (Jo - 1) * t ** (Jo - 2), axis=-1) \
        + _sum(n * J * (J - 1), pi, I, b, J - 2)
    gpt = _sum(n * I * J, pi, I - 1, b, J - 1)
    return _gibbs_pack(T, p, pstar, tau, g, gp, gpp, gt, gtt, gpt)


def region2(p, T) -> dict:
    """Region-2 basic equation g(p, T) (release eqs. 15-17)."""
    return _region2(p, T, False)


def region2m(p, T) -> dict:
    """Supplementary equation for the metastable-vapour region (release eqs. 18-19)."""
    return _region2(p, T, True)


def region3(rho, T) -> dict:
    """Region-3 basic equation f(rho, T) (release eq. 28)."""
    rho, T = np.broadcast_arrays(np.asarray(rho, float), np.asarray(T, float))
    d = rho / RHOC
    tau = TC / T
    n1 = 1.0658070028513
    n, I, J = _K.Region3_n, _K.Region3_Li, _K.Region3_Lj
    ph = n1 * np.log(d) + _sum(n, d, I, tau, J)
    phd = n1 / d + _sum(n * I, d, I - 1, tau, J)
    phdd = -n1 / d ** 2 + _sum(n * I * (I - 1), d, I - 2, tau, J)
    pht = _sum(n * J, d, I, tau, J - 1)
    phtt = _sum(n * J * (J - 1), d, I, tau, J - 2)
    phdt = _sum(n * I * J, d, I - 1, tau, J - 1)
    p = rho * R * T * d * phd
    e = R * T * tau * pht
    s = R * (tau * pht - ph)
    cv = -R * tau ** 2 * phtt
    dpdrho = R * T * (2 * d * phd + d * d * phdd)
    dpdT = rho * R * (d * phd - d * tau * phdt)
    v = 1.0 / rho
    kT = v / dpdrho
    alpha = kT * dpdT
    out = dict(T=T, p=p, v=v, rho=rho, e=e, s=s, h=e + p * v, cv=cv,
               cp=cv + T * dpdT ** 2 * v * v / dpdrho, alpha=alpha, kT=kT,
               f=R * T * ph, dpdT_rho=dpdT, dpdrho_T=dpdrho)
    out["g"] = out["f"] + p * v
    out["c2"] = dpdrho + T * dpdT ** 2 * v * v / cv
    return out


GIBBS = {"1": region1, "2": region2, "2m": region2m}


def state_pT(region: str, p, T) -> dict:
    return GIBBS[region](p, T)


def psat(T):
    """Region-4 saturation pressure [Pa] (release eq. 30); no range check."""
    n = (0, 0.11670521452767E+04, -0.72421316703206E+06, -0.17073846940092E+02,
         0.12020824702470E+05, -0.32325550322333E+07, 0.14915108613530E+02,
         -0.48232657361591E+04, 0.40511340542057E+06, -0.23855557567849E+00,
         0.65017534844798E+03)
    T = np.asarray(T, float)
    th = T + n[9] / (T - n[10])
    A = th ** 2 + n[1] * th + n[2]
    B = n[3] * th ** 2 + n[4] * th + n[5]
    Cc = n[6] * th ** 2 + n[7] * th + n[8]
    return (2 * Cc / (-B + np.sqrt(B * B - 4 * A * Cc))) ** 4 * 1e6


def invert_rho_T(region: str, rho, T, p0, tol=1e-14, itmax=60) -> dict:
    """Solve v(p, T) = 1/rho for p (branch selected by the start value p0)."""
    rho, T, p = np.broadcast_arrays(np.asarray(rho, float), np.asarray(T, float),
                                    np.asarray(p0, float))
    p = p.copy()
    for _ in range(itmax):
        st = GIBBS[region](p, T)
        dv = st["v"] - 1.0 / rho
        p = p + dv / (st["v"] * st["kT"])       # dv/dp = -v kT
        if np.max(np.abs(dv) * rho) < tol:
            break
    return GIBBS[region](p, T)


def invert_rho_e(region: str, rho, e, p0, T0, tol=1e-13, itmax=80) -> dict:
    """Solve v(p,T) = 1/rho, u(p,T) = e by Newton in (p, T), vectorised."""
    rho, e, p, T = np.broadcast_arrays(np.asarray(rho, float), np.asarray(e, float),
                                       np.asarray(p0, float), np.asarray(T0, float))
    p, T = p.copy(), T.copy()
    for _ in range(itmax):
        st = GIBBS[region](p, T)
        r1 = st["v"] - 1.0 / rho
        r2 = st["e"] - e
        v, a, k, cp = st["v"], st["alpha"], st["kT"], st["cp"]
        j11, j12 = -v * k, v * a
        j21, j22 = v * (p * k - T * a), cp - p * v * a
        det = j11 * j22 - j12 * j21               # = -v kT cv
        dp = (-r1 * j22 + r2 * j12) / det
        dT = (-r2 * j11 + r1 * j21) / det
        p = p + dp
        T = T + dT
        if (np.max(np.abs(r1) * rho) < tol
                and np.max(np.abs(r2) / (np.abs(e) + st["cv"] * T)) < tol):
            break
    return GIBBS[region](p, T)


def invert_e_r3(rho, e, T0, tol=1e-14, itmax=60) -> dict:
    """Region 3: solve e(rho, T) = e for T (Newton, slope c_v)."""
    rho, e, T = np.broadcast_arrays(np.asarray(rho, float), np.asarray(e, float),
                                    np.asarray(T0, float))
    T = T.copy()
    for _ in range(itmax):
        st = region3(rho, T)
        r = st["e"] - e
        T = T - r / st["cv"]
        if np.max(np.abs(r) / (np.abs(e) + st["cv"] * T)) < tol:
            break
    return region3(rho, T)


# --------------------------------------------------------------------------
# Chebyshev utilities
# --------------------------------------------------------------------------

def cgl(n: int) -> np.ndarray:
    """Chebyshev-Gauss-Lobatto points x_j = cos(pi j / n), j = 0..n, ascending."""
    return np.cos(np.pi * np.arange(n, -1, -1) / n)


def interp1(fvals: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Chebyshev coefficients of the interpolant through (x_j, f_j)."""
    return np.linalg.solve(C.chebvander(x, len(x) - 1), fvals)


def interp2(F: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Coefficients c[i, j] of sum c_ij T_i(x) T_j(y) interpolating F[i, j] = f(x_i, y_j)."""
    Vx = C.chebvander(x, len(x) - 1)
    Vy = C.chebvander(y, len(y) - 1)
    return np.linalg.solve(Vx, np.linalg.solve(Vy, F.T).T)


def der2(c: np.ndarray, mx: int, my: int) -> np.ndarray:
    """Coefficients of d^mx/dx^mx d^my/dy^my of a 2D Chebyshev series."""
    d = c
    if mx:
        d = C.chebder(d, mx, axis=0)
    if my:
        d = C.chebder(d, my, axis=1)
    return d


def val2(c: np.ndarray, x, y):
    return C.chebval2d(x, y, c)


def tm1(k: int, m: int) -> float:
    """T_k^{(m)}(1) = prod_{j=0}^{m-1} (k^2 - j^2) / (2j + 1)  (= ||T_k^{(m)}||_inf)."""
    out = 1.0
    for j in range(m):
        out *= (k * k - j * j) / (2 * j + 1)
    return out


def lebesgue_bound(n: int) -> float:
    """Upper bound for the Lebesgue constant of Chebyshev (CGL) interpolation."""
    return 2.0 / math.pi * math.log(n + 1) + 1.0
