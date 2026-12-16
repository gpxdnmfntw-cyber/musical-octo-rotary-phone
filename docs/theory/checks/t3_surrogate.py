"""Prototype Chebyshev surrogates (A) s(rho, e) and (B) f(rho, T) (helper for the
T3 checks; mirrors sections 8-12 of T3).  Everything stored is a Chebyshev series
(design decision D15): the potential, the band curves, the blend weight, and the
extension pieces.

Patch coordinates.  t = ln(rho) or rho (density coordinate), z = e (A) or T (B).
One of them is the affine "primary" coordinate u, the other one is sheared:

  shear = "d":  u = (z - u0)/hu,  X = (t - a(u)) / w(u)      (liquid band)
  shear = "z":  u = (t - u0)/hu,  X = (z - a(u)) / w(u)      (vapour, region 3)

a, w are Chebyshev series on u in [-1, 1].  The fitted function S(X, u) is
  (A) sigma = s + ideal R ln(rho)        (B) phi = f - ideal R T ln(rho).

Outside [-1, 1]^2 NO stored polynomial is evaluated out of its range (D10.1):
a, w and S are continued by their order-r Taylor polynomials at the clamped
point, each stored as a Chebyshev series in the extension variable d on the
declared interval [0, d_max].  Beyond d_max the state is INVALID (no number).

Status of every evaluation: IN_TABLE (0), EXTENDED (1), INVALID (2).
"""
from __future__ import annotations

import math

import numpy as np
from numpy.polynomial import chebyshev as C
from numpy.polynomial import polynomial as Pm

import t3_common as tc

R = tc.R
IN_TABLE, EXTENDED, INVALID = 0, 1, 2
STATUS = ("in_table", "extended", "invalid")
ORDER = 3                       # extension / jet order r = m_F + 1 with m_F = 2
_F = (1.0, 1.0, 2.0, 6.0)

# Smoothstep weights as Chebyshev series in t in [-1, 1] (exact rationals, P9.3).
W_QUINTIC = np.array([1 / 2, 75 / 128, 0, -25 / 256, 0, 3 / 256])
W_SEPTIC = np.array([1 / 2, 1225 / 2048, 0, -245 / 2048, 0, 49 / 2048, 0, -5 / 2048])


# ---------------------------------------------------------------------------
# Truncated bivariate Taylor algebra (total order <= 3), vectorised
# ---------------------------------------------------------------------------
class Jet:
    """c[i, j] = d^i/dx1^i d^j/dx2^j f / (i! j!), i + j <= 3, per state."""

    def __init__(self, c):
        self.c = c

    @staticmethod
    def const(v):
        v = np.asarray(v, float)
        c = np.zeros((4, 4) + v.shape)
        c[0, 0] = v
        return Jet(c)

    @staticmethod
    def var(v, axis):
        j = Jet.const(v)
        j.c[(1, 0) if axis == 0 else (0, 1)] = 1.0
        return j

    def _lift(self, o):
        return o if isinstance(o, Jet) else Jet.const(np.broadcast_to(np.asarray(o, float), self.c.shape[2:]))

    def __add__(self, o):
        return Jet(self.c + self._lift(o).c)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.c)

    def __sub__(self, o):
        return Jet(self.c - self._lift(o).c)

    def __rsub__(self, o):
        return Jet(self._lift(o).c - self.c)

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return Jet(self.c * o)
        out = np.zeros_like(self.c)
        for i in range(4):
            for j in range(4 - i):
                for k in range(i + 1):
                    for m in range(j + 1):
                        out[i, j] += self.c[k, m] * o.c[i - k, j - m]
        return Jet(out)

    __rmul__ = __mul__

    def comp(self, g):
        """g(self) for a univariate g given as [g, g', g'', g'''] at self.c[0, 0]."""
        h = Jet(self.c.copy())
        h.c[0, 0] = 0.0
        out = Jet.const(g[0])
        hp = None
        for k in (1, 2, 3):
            hp = h if hp is None else hp * h
            out = out + hp * (g[k] / _F[k])
        return out

    def recip(self):
        a = self.c[0, 0]
        return self.comp([1 / a, -1 / a ** 2, 2 / a ** 3, -6 / a ** 4])

    def __truediv__(self, o):
        return self * o.recip() if isinstance(o, Jet) else Jet(self.c / o)

    def __rtruediv__(self, o):
        return self.recip() * o

    def log(self):
        a = self.c[0, 0]
        return self.comp([np.log(a), 1 / a, -1 / a ** 2, 2 / a ** 3])

    def d(self, axis):
        """Partial derivative (valid to total order 2)."""
        out = np.zeros_like(self.c)
        for i in range(3):
            for j in range(3 - i):
                out[i, j] = (i + 1) * self.c[i + 1, j] if axis == 0 else (j + 1) * self.c[i, j + 1]
        return Jet(out)

    def v(self, i=0, j=0):
        """The partial derivative d^i d^j f itself."""
        return self.c[i, j] * _F[i] * _F[j]


def comp2(D, x, y):
    """S(x, y) for jets x, y; D[i][j] = d^i_x d^j_y S at (x0, y0), i + j <= 3."""
    hx, hy = Jet(x.c.copy()), Jet(y.c.copy())
    hx.c[0, 0] = 0.0
    hy.c[0, 0] = 0.0
    px = [None, hx, hx * hx, hx * hx * hx]
    py = [None, hy, hy * hy, hy * hy * hy]
    out = Jet.const(D[0][0])
    for i in range(4):
        for j in range(4 - i):
            if i + j == 0:
                continue
            term = px[i] if j == 0 else (py[j] if i == 0 else px[i] * py[j])
            out = out + term * (D[i][j] / (_F[i] * _F[j]))
    return out


# ---------------------------------------------------------------------------
# Exact linear maps: Chebyshev coefficients -> edge Taylor jet -> Chebyshev
# series of the order-r Taylor polynomial in the extension variable
# ---------------------------------------------------------------------------
def edge_jet_matrix(n, side, r=ORDER):
    """Rows i = 0..r: [T_k^{(i)}(side)], with the sign for an outward variable
    d = side * (x - side) >= 0 folded in (d/dd = side * d/dx)."""
    E = np.empty((r + 1, n + 1))
    for i in range(r + 1):
        for k in range(n + 1):
            E[i, k] = tc.tm1(k, i) * (side ** (k + i)) * (side ** i)
    return E


def taylor_to_cheb(dmax, r=ORDER):
    """M[m, i]: Chebyshev coefficient m (in tau = 2 d/dmax - 1) of d^i / i!."""
    M = np.zeros((r + 1, r + 1))
    for i in range(r + 1):
        p = Pm.polypow([0.5 * dmax, 0.5 * dmax], i) / math.factorial(i)
        M[: i + 1, i] = C.poly2cheb(p)
    return M


class Patch:
    def __init__(self, name, kind, dens, shear, prim_lo, prim_hi, a_coef, w_coef, ideal,
                 dmax=(4.0, 0.25), w_frac=0.5):
        self.name, self.kind, self.dens, self.shear = name, kind, dens, shear
        self.u0, self.hu = 0.5 * (prim_lo + prim_hi), 0.5 * (prim_hi - prim_lo)
        self.a, self.w = np.asarray(a_coef, float), np.asarray(w_coef, float)
        self.ideal = float(ideal)
        self.dX = float(dmax[0])
        assert np.min(C.chebval(np.linspace(-1, 1, 2001), self.w)) > 0, "band half-width must be positive"
        # Extension of the band curves: order-r Taylor polynomials at u = +-1 as
        # Chebyshev series on [0, du].  Gate (P10.3): c_0 - sum_{k>=1} |c_k| >=
        # w_frac * w(+-1) guarantees w_ext >= w_frac * w(+-1) > 0 on the interval.
        du = float(dmax[1])
        while True:
            M = taylor_to_cheb(du)
            ext = {s: (M @ edge_jet_matrix(len(self.a) - 1, s) @ self.a,
                       M @ edge_jet_matrix(len(self.w) - 1, s) @ self.w) for s in (-1, 1)}
            if all(e[1][0] - np.sum(np.abs(e[1][1:])) >= w_frac * C.chebval(s, self.w)
                   for s, e in ext.items()):
                break
            du *= 0.5
        self.du, self.curve_ext = du, ext
        self.w_min = min(min(e[1][0] - np.sum(np.abs(e[1][1:])) for e in ext.values()),
                         float(np.min(C.chebval(np.linspace(-1, 1, 2001), self.w))))
        self.c = None

    # -- coordinates --------------------------------------------------------
    def dens_coord(self, rho):
        return np.log(rho) if self.dens == "log" else np.asarray(rho, float)

    def to_phys(self, X, u):
        """(X, u) in [-1,1]^2 -> (rho, z)."""
        s = C.chebval(u, self.a) + X * C.chebval(u, self.w)
        p = self.u0 + self.hu * u
        t, z = (s, p) if self.shear == "d" else (p, s)
        return (np.exp(t) if self.dens == "log" else t), z

    def to_phys_ext(self, X, u):
        """As to_phys, with the EXTENDED band curves (for tests outside the patch)."""
        A, W, _, _ = self._curves(np.asarray(u, float))
        s, p = A[0] + X * W[0], self.u0 + self.hu * np.asarray(u, float)
        t, z = (s, p) if self.shear == "d" else (p, s)
        return (np.exp(t) if self.dens == "log" else t), z

    def _curves(self, u):
        """a, w and derivatives up to order 3 w.r.t. u; never evaluates the
        stored series outside [-1, 1].  Returns (A[4], W[4], side, ok)."""
        u = np.asarray(u, float)
        side = np.where(u > 1, 1, np.where(u < -1, -1, 0))
        ok = np.abs(u) <= 1 + self.du
        A = [np.full(u.shape, np.nan) for _ in range(4)]
        W = [np.full(u.shape, np.nan) for _ in range(4)]
        m = side == 0
        for k in range(4):
            A[k][m] = C.chebval(u[m], C.chebder(self.a, k) if k else self.a)
            W[k][m] = C.chebval(u[m], C.chebder(self.w, k) if k else self.w)
        for s in (-1, 1):
            m = (side == s) & ok
            if not m.any():
                continue
            tau = 2 * s * (u[m] - s) / self.du - 1
            sc = 2 * s / self.du
            for k in range(4):
                A[k][m] = C.chebval(tau, C.chebder(self.curve_ext[s][0], k) if k else self.curve_ext[s][0]) * sc ** k
                W[k][m] = C.chebval(tau, C.chebder(self.curve_ext[s][1], k) if k else self.curve_ext[s][1]) * sc ** k
        return A, W, side, ok

    def to_ref(self, rho, z):
        t = self.dens_coord(rho)
        sh, pr = (t, z) if self.shear == "d" else (z, t)
        u = (np.asarray(pr, float) - self.u0) / self.hu
        A, W, _, _ = self._curves(u)
        return (sh - A[0]) / W[0], u

    # -- fit ----------------------------------------------------------------
    def fit(self, n, potential):
        """Interpolate potential(rho, z) on the (n+1)^2 tensor CGL grid and build
        the extension pieces (Chebyshev series, exact linear maps of c)."""
        x = tc.cgl(n)
        X, U = np.meshgrid(x, x, indexing="ij")
        rho, z = self.to_phys(X, U)
        self.set_coef(tc.interp2(potential(rho, z), x, x))
        return self

    def set_coef(self, c):
        self.c = c
        nX, nu = c.shape[0] - 1, c.shape[1] - 1
        LX = {0: np.eye(nX + 1)}
        Lu = {0: np.eye(nu + 1)}
        for s in (-1, 1):
            LX[s] = taylor_to_cheb(self.dX) @ edge_jet_matrix(nX, s)
            Lu[s] = taylor_to_cheb(self.du) @ edge_jet_matrix(nu, s)
        self.piece = {(sx, su): LX[sx] @ c @ Lu[su].T for sx in (-1, 0, 1) for su in (-1, 0, 1)}

    # -- reference-space derivatives with extension ---------------------------
    def _ref_derivs(self, X, u, side_u, ok):
        """D[i][j] = d^i_X d^j_u S_ext, i + j <= 3, and the status."""
        side_X = np.where(X > 1, 1, np.where(X < -1, -1, 0))
        ok = ok & (np.abs(X) <= 1 + self.dX) & np.isfinite(X)
        status = np.where(ok, np.where((side_X == 0) & (side_u == 0), IN_TABLE, EXTENDED), INVALID)
        D = [[np.full(X.shape, np.nan) for _ in range(4)] for _ in range(4)]
        for sx in (-1, 0, 1):
            for su in (-1, 0, 1):
                m = (side_X == sx) & (side_u == su) & ok
                if not m.any():
                    continue
                lx, fx = (X[m], 1.0) if sx == 0 else (2 * sx * (X[m] - sx) / self.dX - 1, 2 * sx / self.dX)
                lu, fu = (u[m], 1.0) if su == 0 else (2 * su * (u[m] - su) / self.du - 1, 2 * su / self.du)
                G = self.piece[sx, su]
                for i in range(4):
                    for j in range(4 - i):
                        D[i][j][m] = tc.val2(tc.der2(G, i, j), lx, lu) * fx ** i * fu ** j
        return D, status

    def jet(self, rho, z):
        """3-jet of the full potential (s or f) in (rho, z), and the status."""
        rho, z = np.broadcast_arrays(np.asarray(rho, float), np.asarray(z, float))
        rj, zj = Jet.var(rho, 0), Jet.var(z, 1)
        lnr = rj.log()
        tj = lnr if self.dens == "log" else rj
        sh, pr = (tj, zj) if self.shear == "d" else (zj, tj)
        uj = (pr - self.u0) / self.hu
        A, W, side_u, ok = self._curves(uj.c[0, 0])
        Xj = (sh - uj.comp(A)) / uj.comp(W)
        D, status = self._ref_derivs(Xj.c[0, 0], uj.c[0, 0], side_u, ok)
        S = comp2(D, Xj, uj)
        if self.ideal:
            S = S - lnr * (self.ideal * R) if self.kind == "A" else S + lnr * zj * (self.ideal * R)
        return S, status


class Table:
    """One phase: a chain of patches ordered along ONE physical coordinate
    c = z (e or T; coord = "z") or c = ln(rho) (coord = "d"), consecutive patches
    joined by a partition-of-unity blend on the band lo_i < c < hi_i (D9.4):
        psi = omega psi_i + (1 - omega) psi_{i+1},  omega = 1 - W(2 (c - lo_i)/(hi_i - lo_i) - 1),
    W the septic smoothstep stored as a Chebyshev series."""

    def __init__(self, kind, patches, coord="z", bands=(), weight=W_SEPTIC):
        self.kind, self.patches, self.coord, self.bands, self.weight = kind, list(patches), coord, list(bands), weight
        assert len(self.bands) == len(self.patches) - 1

    def weight_jet(self, i, rho, z):
        """omega of band i as a jet in (rho, z)."""
        lo, hi = self.bands[i]
        cj = Jet.var(z, 1) if self.coord == "z" else Jet.var(rho, 0).log()
        tau = (cj - lo) * (2.0 / (hi - lo)) - 1.0
        up = [C.chebval(tau.c[0, 0], C.chebder(self.weight, k) if k else self.weight) for k in range(4)]
        return 1.0 - tau.comp(up)

    def zone(self, rho, z):
        """2k: patch k only; 2i + 1: blend zone between patches i and i + 1."""
        c = np.asarray(z if self.coord == "z" else np.log(rho), float) + 0.0 * np.asarray(rho, float)
        zone = np.zeros(c.shape, int)
        for i, (lo, hi) in enumerate(self.bands):
            zone = np.where(c > lo, 2 * i + 1, zone)
            zone = np.where(c >= hi, 2 * i + 2, zone)
        return zone

    def jet(self, rho, z):
        rho, z = np.broadcast_arrays(np.asarray(rho, float), np.asarray(z, float))
        zone = self.zone(rho, z)
        c = np.full((4, 4) + rho.shape, np.nan)
        status = np.full(rho.shape, INVALID)
        for k, P in enumerate(self.patches):
            m = zone == 2 * k
            if m.any():
                J, st = P.jet(rho[m], z[m])
                c[:, :, m], status[m] = J.c, st
        for i in range(len(self.bands)):
            m = zone == 2 * i + 1
            if m.any():
                J1, s1 = self.patches[i].jet(rho[m], z[m])
                J2, s2 = self.patches[i + 1].jet(rho[m], z[m])
                om = self.weight_jet(i, rho[m], z[m])
                c[:, :, m] = (J2 + om * (J1 - J2)).c
                status[m] = np.maximum(s1, s2)
        return Jet(c), status

    def props(self, rho, z):
        return props_A(self, rho, z) if self.kind == "A" else props_B_rhoT(self, rho, z)


def _finish(out, status):
    """No number is returned for a rejected state: T <= 0, c^2 <= 0 or non-finite."""
    with np.errstate(invalid="ignore"):
        bad = ~(np.isfinite(out["T"]) & np.isfinite(out["p"]) & np.isfinite(out["c2"])
                & (out["T"] > 0) & (out["c2"] > 0))
    status = np.where(bad, INVALID, status)
    for k in out:
        out[k] = np.where(status == INVALID, np.nan, out[k])
    out["status"] = status
    return out


def props_A(tab, rho, e):
    """All outputs of candidate (A) from the 3-jet of s(rho, e) (D3.1, P3.2)."""
    S, status = tab.jet(rho, e)
    z0 = 0 * S.c[0, 0]
    rj, ej = Jet.var(np.asarray(rho, float) + z0, 0), Jet.var(np.asarray(e, float) + z0, 1)
    Sr, Se = S.d(0), S.d(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        T = Se.recip()
        p = -(rj * rj) * Sr * T
        c2 = p.d(0) + p * p.d(1) / (rj * rj)
        g = ej + p / rj - T * S
        out = dict(T=T.v(), p=p.v(), s=S.v(), e=ej.v(), g=g.v(), c2=c2.v(), cv=1.0 / T.v(0, 1), pot=S.v(),
                   T_r=T.v(1, 0), T_e=T.v(0, 1), p_r=p.v(1, 0), p_e=p.v(0, 1), g_r=g.v(1, 0), g_e=g.v(0, 1),
                   c2_r=c2.v(1, 0), c2_e=c2.v(0, 1), dpdrho_T=p.v(1, 0) - p.v(0, 1) * T.v(1, 0) / T.v(0, 1))
    return _finish(out, status)


def props_B_rhoT(tab, rho, T):
    """All outputs of candidate (B) at given (rho, T) from the 3-jet of f (D4.1, P4.2)."""
    F, status = tab.jet(rho, T)
    z0 = 0 * F.c[0, 0]
    rj, Tj = Jet.var(np.asarray(rho, float) + z0, 0), Jet.var(np.asarray(T, float) + z0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = rj * rj * F.d(0)
        s = -F.d(1)
        e = F + Tj * s
        cv = e.d(1)
        c2 = p.d(0) + Tj * p.d(1) * p.d(1) / (rj * rj * cv)
        g = F + p / rj
        cv0, er = cv.v(), e.v(1, 0)
        out = dict(T=Tj.v(), p=p.v(), s=s.v(), e=e.v(), g=g.v(), c2=c2.v(), cv=cv0, pot=F.v(),
                   T_r=-er / cv0, T_e=1 / cv0, p_r=p.v(1, 0) - p.v(0, 1) * er / cv0, p_e=p.v(0, 1) / cv0,
                   c2_r=c2.v(1, 0) - c2.v(0, 1) * er / cv0, c2_e=c2.v(0, 1) / cv0, dpdrho_T=p.v(1, 0))
        out["g_r"] = out["p_r"] / rho - out["s"] * out["T_r"]
        out["g_e"] = out["p_e"] / rho - out["s"] * out["T_e"]
    return _finish(out, status)


def props_B(tab, rho, e, T0, tol=1e-13, itmax=40):
    """Inner Newton for T(rho, e).  No clipping: a Newton step that lands on an
    INVALID state (or c_v <= 0) is halved up to 8 times; a state that cannot be
    converged is returned INVALID.  Returns properties with 'its' and 'status'."""
    rho, e = np.broadcast_arrays(np.asarray(rho, float), np.asarray(e, float))
    T = np.array(np.broadcast_to(T0, rho.shape), float)
    its = np.zeros(rho.shape, int)
    done = np.zeros(rho.shape, bool)

    def usable(pr):
        with np.errstate(invalid="ignore"):
            return (pr["status"] != INVALID) & (pr["cv"] > 0)

    pr = props_B_rhoT(tab, rho, T)
    dead = ~usable(pr)
    for _ in range(itmax):
        with np.errstate(invalid="ignore"):
            r = pr["e"] - e
            done = ~dead & (np.abs(r) <= tol * (np.abs(e) + pr["cv"] * T))
        act = ~dead & ~done
        if not act.any():
            break
        with np.errstate(invalid="ignore"):
            step = np.where(act, -r / pr["cv"], 0.0)
        Tn = T + step
        prn = props_B_rhoT(tab, rho, Tn)
        for _h in range(8):
            bad = act & ~usable(prn)
            if not bad.any():
                break
            step = np.where(bad, 0.5 * step, step)
            Tn = T + step
            prn = props_B_rhoT(tab, rho, Tn)
        bad = act & ~usable(prn)
        dead |= bad
        T = np.where(act & ~bad, Tn, T)
        its += act & ~bad
        pr = props_B_rhoT(tab, rho, T)
    pr["status"] = np.where(dead | ~done, INVALID, pr["status"])
    for k in pr:
        if k != "status":
            pr[k] = np.where(pr["status"] == INVALID, np.nan, pr[k])
    pr["its"] = its
    return pr


def evaluate(tab, rho, e, T0=None):
    """Common interface of both candidates: state (rho, e) -> properties + status."""
    return props_A(tab, rho, e) if tab.kind == "A" else props_B(tab, rho, e, T0)


# ---------------------------------------------------------------------------
# Admissible domains of the prototype (D2.5) and patch construction
# ---------------------------------------------------------------------------
P_HI = 25e6                         # upper pressure of the liquid domain
T_TOP1 = 623.15                     # region 1 / region 3 boundary
T_L_SPLIT = (430.0, 460.0)          # overlap of the two region-1 patches
T_BL = (605.0, T_TOP1)              # region-1 -> region-3 transition band (liquid)
T3_LO, T3_HI = 596.0, 652.0         # temperature range of the region-3 patches
RHO3_V, RHO3_L = (95.0, 400.0), (250.0, 700.0)   # density ranges of the region-3 patches
RHO_V_LO = 0.004                    # lowest vapour density (rho''(273.16 K) = 0.00485)
RHO_V_SPLIT = (3.0, 6.0)            # overlap of the two region-2 patches
RHO_BL = (100.0, 125.0)             # region-2 -> region-3 transition band (vapour)
T_V_HI = 700.0
N1_R3 = 1.0658070028513             # coefficient of ln(delta) in the region-3 equation
CURVE_DEG = dict(L=10, V=6, R=12)    # band curves: as low a degree as covers the domain (R8.3)
DP_MARGIN, DT_MARGIN = 0.1e6, 0.3   # patches are built slightly larger than the claimed domain
# Degrees of the prototype tables: the smallest N in {8, 12, ..., 36} for which the
# patch meets every row of the tolerance table (section 7) on the common state set;
# asserted by t3_surrogate_fit.py.
DEGREES = dict(A=dict(L1a=12, L1b=16, R3L=16, V2a=32, V2b=24, R3V=12),
               B=dict(L1a=12, L1b=20, R3L=12, V2a=28, V2b=20, R3V=8))


def p_lo_liquid(T):
    """Lower pressure limit of the liquid domain: superheated-liquid window."""
    return tc.psat(T) - 4e6 * np.tanh((tc.TC - T) / 60.0)


def liquid_claim_r3(st):
    """Region-3 states of the liquid domain: rho >= rho_c, kappa_T > 0, p <= 25 MPa
    and, below T_c, p >= p_lo(T) (the same superheat window as in region 1)."""
    T = np.asarray(st["T"], float)
    plo = np.where(T < tc.TC, p_lo_liquid(np.minimum(T, tc.TC)), -np.inf)
    return (st["rho"] >= tc.RHOC) & (st["dpdrho_T"] > 0) & (st["p"] <= P_HI) & (st["p"] >= plo)


def subcooling(Ts):
    """Admissible subcooling of the vapour at saturation temperature Ts (narrowed
    towards 623.15 K, where the fold of eq. 15 is only 9 K away)."""
    return 10.0 * np.tanh((tc.TC - Ts) / 40.0)


def e_sat_liq(T):
    return float(tc.region1(tc.psat(T), T)["e"])


def e_of_T_liquid(T):
    """(A): the e-value that replaces the temperature T as a patch/band limit."""
    if T <= 273.16:
        return -1.5e3
    return float(tc.region1(P_HI, T)["e"]) if T >= T_TOP1 else float(tc.region1(p_lo_liquid(T), T)["e"])


def _fit(u, t, deg, outward):
    """Least-squares Chebyshev fit of a boundary curve, then shifted outward
    (outward = -1: lower curve, +1: upper curve) by its largest residual, so that
    the patch contains the curve."""
    m = np.abs(u) <= 1.03
    c = C.chebfit(u[m], t[m], deg)
    m = np.abs(u) <= 1.0
    c[0] += outward * max(float(np.max(outward * (t[m] - C.chebval(u[m], c)))), 0.0)
    return c


def liquid_patch(kind, name, T_lo, T_hi):
    """Region 1: p_lo(T) <= p <= 25 MPa.  (B): T_lo..T_hi.  (A): the e-range
    e_of_T_liquid(T_lo)..e_of_T_liquid(T_hi)."""
    Ts = np.linspace(T_lo - 12.0, T_hi + 12.0, 600)
    lo = tc.region1(p_lo_liquid(Ts) - DP_MARGIN, Ts)
    hi = tc.region1(P_HI + DP_MARGIN, Ts)
    if kind == "B":
        z_lo, z_hi, zl, zh = (T_lo - DT_MARGIN if T_lo <= 273.16 else T_lo), T_hi, Ts, Ts
    else:
        z_lo, z_hi, zl, zh = e_of_T_liquid(T_lo), e_of_T_liquid(T_hi), lo["e"], hi["e"]
    sc = lambda z: (z - 0.5 * (z_lo + z_hi)) / (0.5 * (z_hi - z_lo))
    ql, qh = _fit(sc(zl), np.log(lo["rho"]), CURVE_DEG["L"], -1), _fit(sc(zh), np.log(hi["rho"]), CURVE_DEG["L"], +1)
    return Patch(name, kind, "log", "d", z_lo, z_hi, 0.5 * (ql + qh), 0.5 * (qh - ql), ideal=0)


def _vapour_low_curve(margin=DT_MARGIN):
    Ts = np.linspace(258.0, 642.0, 1200)
    return Ts, tc.region2(tc.psat(Ts), Ts - subcooling(Ts) - margin)


def vapour_T_low(rho):
    """Claimed lower temperature limit of the vapour domain at density rho."""
    _, lo = _vapour_low_curve(0.0)
    return np.interp(np.log(rho), np.log(lo["rho"]), lo["T"])


def vapour_patch(kind, name, rho_lo, rho_hi):
    """Region 2 (eq. 15): rho_lo <= rho <= rho_hi, from the subcooling limit
    T_sat - subcooling(T_sat) (at the pressure p_sat(T_sat)) up to 700 K."""
    Ts, lo = _vapour_low_curve()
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
        top = tc.invert_rho_T("2", np.exp(qq), T_V_HI + DT_MARGIN, np.exp(qq) * R * T_V_HI)
        zh = _fit(sc(qq), top["e"], CURVE_DEG["V"], +1)
    return Patch(name, kind, "log", "z", q_lo, q_hi, 0.5 * (zl + zh), 0.5 * (zh - zl), ideal=1, dmax=(1.0, 0.25))


def region3_patch(kind, name, rho_lo, rho_hi):
    """Region 3 (through its loop and the critical point): rho_lo..rho_hi,
    T3_LO..T3_HI, linear density coordinate, n_1 R T ln(rho) carried analytically."""
    if kind == "B":
        a, w = [0.5 * (T3_LO + T3_HI)], [0.5 * (T3_HI - T3_LO)]
    else:
        rr = np.linspace(rho_lo - 10, rho_hi + 10, 500)
        sc = (rr - 0.5 * (rho_lo + rho_hi)) / (0.5 * (rho_hi - rho_lo))
        el = _fit(sc, tc.region3(rr, T3_LO)["e"], CURVE_DEG["R"], -1)
        eh = _fit(sc, tc.region3(rr, T3_HI)["e"], CURVE_DEG["R"], +1)
        a, w = 0.5 * (el + eh), 0.5 * (eh - el)
    return Patch(name, kind, "lin", "z", rho_lo, rho_hi, a, w, ideal=N1_R3, dmax=(1.0, 0.25))


LAYOUT = dict(
    L1a=("1", lambda k: liquid_patch(k, "L1a", 273.16, T_L_SPLIT[1])),
    L1b=("1", lambda k: liquid_patch(k, "L1b", T_L_SPLIT[0], T_TOP1)),
    R3L=("3", lambda k: region3_patch(k, "R3L", *RHO3_L)),
    V2a=("2", lambda k: vapour_patch(k, "V2a", 0.98 * RHO_V_LO, RHO_V_SPLIT[1])),
    V2b=("2", lambda k: vapour_patch(k, "V2b", RHO_V_SPLIT[0], RHO_BL[1])),
    R3V=("3", lambda k: region3_patch(k, "R3V", *RHO3_V)),
)
SOURCE = {k: v[0] for k, v in LAYOUT.items()}


def make_patch(name, kind):
    return LAYOUT[name][1](kind)


def reference(src, kind, rho, z):
    """Exact IF97 state of equation src ("1", "2", "3") at (rho, z), z = e (A) or T (B)."""
    rho, z = np.broadcast_arrays(np.asarray(rho, float), np.asarray(z, float))
    if src == "3":
        return tc.region3(rho, z) if kind == "B" else tc.invert_e_r3(rho, z, 600.0 + 0 * rho)

    def at_T(T):
        p0 = 30e6 * np.ones_like(rho) if src == "1" else rho * R * T * 0.9
        return tc.invert_rho_T(src, rho, T, p0)

    if kind == "B":
        st = at_T(z)
    else:
        T = (273.15 + z / 4300.0) if src == "1" else np.full_like(rho, 520.0)
        for _ in range(60):
            st = at_T(T)
            r = st["e"] - z
            if np.max(np.abs(r) / (np.abs(z) + st["cv"] * T)) < 1e-10:
                break
            T = T - r / st["cv"]
        st = tc.invert_rho_e(src, rho, z, st["p"], st["T"])
        assert np.max(np.abs(st["e"] - z) / (np.abs(z) + st["cv"] * st["T"])) < 1e-11
    assert np.max(np.abs(st["v"] * rho - 1.0)) < 1e-11, "reference inversion failed"
    return st


def potential(patch, src=None):
    src = src or SOURCE[patch.name]

    def fn(rho, z):
        st = reference(src, patch.kind, rho, z)
        if patch.kind == "A":
            return st["s"] + patch.ideal * R * np.log(rho)
        return st["f"] - patch.ideal * R * z * np.log(rho)
    return fn


def ref_c2_grad(src, st):
    """Reference third-derivative quantities (c^2)_rho|e and (c^2)_e|rho by
    central differences of the exact c^2 in the native variables of the equation,
    mapped to (rho, e) with the exact first-order Jacobian."""
    T, rho = st["T"], st["rho"]
    if src == "3":
        hr, hT = 1e-5 * rho, 1e-3
        c_r = (tc.region3(rho + hr, T)["c2"] - tc.region3(rho - hr, T)["c2"]) / (2 * hr)
        c_T = (tc.region3(rho, T + hT)["c2"] - tc.region3(rho, T - hT)["c2"]) / (2 * hT)
        e_r = (st["p"] - T * st["dpdT_rho"]) / rho ** 2
        return c_r - c_T * e_r / st["cv"], c_T / st["cv"]
    fn = tc.GIBBS[src]
    p = st["p"]
    hp = np.maximum(1e-5 * np.abs(p), 1e-6 * rho * st["c2"])
    hT = 1e-2
    c_p = (fn(p + hp, T)["c2"] - fn(p - hp, T)["c2"]) / (2 * hp)
    c_T = (fn(p, T + hT)["c2"] - fn(p, T - hT)["c2"]) / (2 * hT)
    v, k, al = st["v"], st["kT"], st["alpha"]
    r_p, r_T = rho * k, -rho * al
    e_p, e_T = v * (p * k - T * al), st["cp"] - p * v * al
    det = r_p * e_T - r_T * e_p
    return (c_p * e_T - c_T * e_p) / det, (c_T * r_p - c_p * r_T) / det


def liquid_bands(kind):
    f = (lambda T: T) if kind == "B" else e_of_T_liquid
    return [(f(T_L_SPLIT[0]), f(T_L_SPLIT[1])), (f(T_BL[0]), f(T_BL[1]))]


def vapour_bands():
    return [tuple(np.log(RHO_V_SPLIT)), tuple(np.log(RHO_BL))]


def build(kind, degrees):
    """The prototype table set of one candidate.  degrees: dict patch name -> N.
    Liquid table: L1a (+) L1b (+) R3L, chained in z = e or T.
    Vapour table: V2a (+) V2b (+) R3V, chained in ln(rho)."""
    P = {name: make_patch(name, kind) for name in LAYOUT}
    for name, patch in P.items():
        patch.fit(degrees[name], potential(patch))
    P["liq"] = Table(kind, [P["L1a"], P["L1b"], P["R3L"]], "z", liquid_bands(kind))
    P["vap"] = Table(kind, [P["V2a"], P["V2b"], P["R3V"]], "d", vapour_bands())
    return P


# ---------------------------------------------------------------------------
# Tolerance table (section 7, decision D-1) and common state sets
# ---------------------------------------------------------------------------
DT_SAT_TARGET = 0.35e-3     # K: one tenth of the 3.5 mK defect of IF97 regions 1/2 vs region 4
TOL = dict(T=1e-3, p=1e-6, c2=1e-4, cv=1e-4, d3=5e-2)


def ds_fg(T):
    """s_v - s_l of the IF97 equations on the region-4 line, T clipped to 273.16..623.15 K."""
    T = np.clip(T, 273.16, T_TOP1)
    ps = tc.psat(T)
    return tc.region2(ps, T)["s"] - tc.region1(ps, T)["s"]


def tol_g(T):
    """|dg| <= (s_v - s_l)(T) dT_target / 2 per phase, so that the two phase errors
    together shift T_sat by at most dT_target AT THE SAME STATE (P7.3)."""
    return 0.5 * ds_fg(T) * DT_SAT_TARGET


def errors(pr, ref, src):
    """Maximum errors of one candidate on a reference state set, in the units of TOL."""
    cr, ce = ref["c2_grad"] if "c2_grad" in ref else ref_c2_grad(src, ref)
    rho = ref["rho"]
    d3 = np.maximum(np.abs(pr["c2_r"] - cr) * rho, np.abs(pr["c2_e"] - ce) * ref["cv"] * ref["T"]) / ref["c2"]
    return dict(T=np.max(np.abs(pr["T"] - ref["T"])),
                p=np.max(np.abs(pr["p"] - ref["p"]) / (rho * ref["c2"])),
                c2=np.max(np.abs(pr["c2"] / ref["c2"] - 1)),
                cv=np.max(np.abs(pr["cv"] / ref["cv"] - 1)),
                g=np.max(np.abs(pr["g"] - ref["g"])),
                gr=np.max(np.abs(pr["g"] - ref["g"]) / tol_g(ref["T"])),
                d3=np.max(d3),
                pot=np.max(np.abs(pr["s"] - ref["s"])))


def meets(e):
    return bool(all(e[k] <= TOL[k] for k in TOL) and e["gr"] <= 1.0)


def sample_claimed(name, n, rng):
    """Exact IF97 states of the claimed domain served by patch `name` (interior,
    edges and corners), independent of the candidate."""
    fr, uu = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    k = n // 8
    fr[:k], fr[k:2 * k] = 0.0, 1.0                    # the two long edges
    uu[2 * k:3 * k], uu[3 * k:4 * k] = 0.0, 1.0       # the two short edges
    fr[4 * k:4 * k + 4], uu[4 * k:4 * k + 4] = (0, 0, 1, 1), (0, 1, 0, 1)   # corners
    if name in ("L1a", "L1b"):
        lo, hi = (273.16, T_L_SPLIT[0]) if name == "L1a" else (T_L_SPLIT[1], T_BL[0])
        T = lo + uu * (hi - lo)
        st = tc.region1(p_lo_liquid(T) + fr * (P_HI - p_lo_liquid(T)), T)
    elif name in ("V2a", "V2b"):
        lo, hi = (RHO_V_LO, RHO_V_SPLIT[0]) if name == "V2a" else (RHO_V_SPLIT[1], RHO_BL[0])
        rho = np.exp(np.log(lo) + uu * np.log(hi / lo))
        Tl = vapour_T_low(rho)
        st = reference("2", "B", rho, Tl + fr * (T_V_HI - Tl))
    else:
        lo, hi = (RHO_BL[1], tc.RHOC) if name == "R3V" else (tc.RHOC, RHO3_L[1])
        st = tc.region3(lo + uu * (hi - lo), T_TOP1 + fr * (650.0 - T_TOP1))
        m = liquid_claim_r3(st) if name == "R3L" else (st["dpdrho_T"] > 0)
        st = {k_: v[m] for k_, v in st.items()}
    st = {k_: np.asarray(v, float) for k_, v in st.items()}
    st["c2_grad"] = ref_c2_grad(SOURCE[name], st)
    return st


def equilibrium(fl, fv, P, x0, zs):
    """Solve p_l = p_v = P, T_l = T_v, g_l = g_v for (ln rho_l, z_l/zs, ln rho_v, z_v/zs)."""
    from scipy.optimize import root

    def F(x):
        a, b = fl(np.exp(x[0]), x[1] * zs), fv(np.exp(x[2]), x[3] * zs)
        return [float(a["p"]) / P - 1, float(b["p"]) / P - 1,
                float(a["T"] - b["T"]) / 600.0, float(a["g"] - b["g"]) / 1e5]

    sol = root(F, x0, method="hybr", tol=1e-14)
    a, b = fl(np.exp(sol.x[0]), sol.x[1] * zs), fv(np.exp(sol.x[2]), sol.x[3] * zs)
    return a, b, float(np.max(np.abs(F(sol.x))))
