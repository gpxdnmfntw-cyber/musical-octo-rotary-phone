# SPDX-License-Identifier: MIT
"""In-memory table model and the Python reference evaluator (mirrors docs/eos/table-format.md).

A phase table is a chain of patches along one blend coordinate zeta (T3 D9.4). A patch is a
sheared Chebyshev tensor series with declared extension pieces (T3 D10.1). Nothing here ever
evaluates a stored series outside [-1, 1].
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import chebyshev as C

import cheb
from jets import Jet

R = 461.526
IN_TABLE, EXTENDED, INVALID = 0, 1, 2
STATUS_NAMES = ("in_table", "extended", "invalid")
ORDER = 3  # jet / extension order r = m_F + 1, m_F = 2 (ruling D-4)


@dataclass
class Patch:
    name: str
    source: str          # IF97 equation sampled: "1", "2", "3"
    dens: str            # "log": t = ln(rho); "lin": t = rho
    shear: str           # "d": u from z, X from t (liquid); "z": u from t, X from z
    u0: float
    hu: float
    a: np.ndarray        # band centre, Chebyshev on u in [-1, 1]
    w: np.ndarray        # band half-width, Chebyshev on u in [-1, 1]
    carried: float       # coefficient kappa of the carried log term
    dX: float            # declared extension length in X
    du: float            # declared extension length in u
    a_ext: dict = field(default_factory=dict)   # side -> Chebyshev coeffs in tau_u (r+1)
    w_ext: dict = field(default_factory=dict)
    c: np.ndarray | None = None                  # c[i, j] multiplies T_i(X) T_j(u)
    pieces: dict = field(default_factory=dict)   # (sx, su) -> 2D Chebyshev coefficients
    w_gate: dict = field(default_factory=dict)   # side -> b0 - sum|b_k| of w_ext (P10.3)

    # ---------------------------------------------------------------- geometry
    def build_curve_extensions(self, w_frac: float = 0.5) -> None:
        """Order-r continuation of a, w past u = +-1 as Chebyshev series on [0, du]; halve du
        until the P10.3 gate b0 - sum_{k>=1}|b_k| >= w_frac * w(+-1) holds on both sides."""
        du = self.du
        while True:
            ext = {}
            for s in (-1, 1):
                ext[s] = (cheb.extension_map(len(self.a) - 1, s, du, ORDER) @ self.a,
                          cheb.extension_map(len(self.w) - 1, s, du, ORDER) @ self.w)
            gate = {s: float(e[1][0] - np.sum(np.abs(e[1][1:]))) for s, e in ext.items()}
            if all(gate[s] >= w_frac * C.chebval(s, self.w) for s in (-1, 1)):
                break
            du *= 0.5
        self.du = du
        self.a_ext = {s: ext[s][0] for s in ext}
        self.w_ext = {s: ext[s][1] for s in ext}
        self.w_gate = gate

    def build_pieces(self) -> None:
        """Interior series and the eight extension pieces, exact linear images of c."""
        nX, nu = self.c.shape[0] - 1, self.c.shape[1] - 1
        LX = {0: np.eye(nX + 1)}
        Lu = {0: np.eye(nu + 1)}
        for s in (-1, 1):
            LX[s] = cheb.extension_map(nX, s, self.dX, ORDER)
            Lu[s] = cheb.extension_map(nu, s, self.du, ORDER)
        self.pieces = {(sx, su): LX[sx] @ self.c @ Lu[su].T for sx in (-1, 0, 1) for su in (-1, 0, 1)}

    def dens_coord(self, rho):
        return np.log(rho) if self.dens == "log" else np.asarray(rho, float)

    def to_phys(self, X, u):
        """(X, u) in [-1,1]^2 -> (rho, z)."""
        s = C.chebval(u, self.a) + X * C.chebval(u, self.w)
        p = self.u0 + self.hu * u
        t, z = (s, p) if self.shear == "d" else (p, s)
        return (np.exp(t) if self.dens == "log" else t), z

    def curves(self, u):
        """a, w and their u-derivatives up to order 3; extension series for |u| > 1;
        NaN beyond the declared interval."""
        u = np.asarray(u, float)
        side = np.where(u > 1, 1, np.where(u < -1, -1, 0))
        # interval guard by construction (format section 3): d = |u| - 1 <= du, tau clamped to [-1, 1]
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(u) & (np.abs(u) - 1 <= self.du)
        A = [np.full(u.shape, np.nan) for _ in range(4)]
        W = [np.full(u.shape, np.nan) for _ in range(4)]
        m = (side == 0) & ok
        for k in range(4):
            A[k][m] = cheb.val1(self.a, u[m], k)
            W[k][m] = cheb.val1(self.w, u[m], k)
        for s in (-1, 1):
            m = (side == s) & ok
            if not m.any():
                continue
            tau = np.clip(2 * (np.abs(u[m]) - 1) / self.du - 1, -1.0, 1.0)
            sc = 2 * s / self.du
            for k in range(4):
                A[k][m] = cheb.val1(self.a_ext[s], tau, k) * sc ** k
                W[k][m] = cheb.val1(self.w_ext[s], tau, k) * sc ** k
        return A, W, side, ok

    def ref_derivs(self, X, u, side_u, ok):
        """D[(i, j)] = d^i_X d^j_u S, i + j <= 3, with the extension; and the geometric status."""
        side_X = np.where(X > 1, 1, np.where(X < -1, -1, 0))
        with np.errstate(invalid="ignore"):
            ok = ok & np.isfinite(X) & (np.abs(X) - 1 <= self.dX)
        status = np.where(ok, np.where((side_X == 0) & (side_u == 0), IN_TABLE, EXTENDED), INVALID)
        D = {(i, j): np.full(X.shape, np.nan) for i in range(4) for j in range(4 - i)}
        for sx in (-1, 0, 1):
            for su in (-1, 0, 1):
                m = (side_X == sx) & (side_u == su) & ok
                if not m.any():
                    continue
                clip = lambda d, dm: np.clip(2 * d / dm - 1, -1.0, 1.0)  # noqa: E731
                lx, fx = (X[m], 1.0) if sx == 0 else (clip(np.abs(X[m]) - 1, self.dX), 2 * sx / self.dX)
                lu, fu = (u[m], 1.0) if su == 0 else (clip(np.abs(u[m]) - 1, self.du), 2 * su / self.du)
                G = self.pieces[sx, su]
                for (i, j) in D:
                    D[i, j][m] = cheb.val2(cheb.der2(G, i, j), lx, lu) * fx ** i * fu ** j
        return D, status

    def jet(self, kind: str, rho, z):
        """3-jet of the physical potential (s (A) or f (B)) in (rho, z), and the status."""
        rho, z = np.broadcast_arrays(np.asarray(rho, float), np.asarray(z, float))
        rho, z = rho.ravel(), z.ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            rj, zj = Jet.var(rho, 0, ORDER), Jet.var(z, 1, ORDER)
            lnr = rj.log()
            tj = lnr if self.dens == "log" else rj
            sh, pr = (tj, zj) if self.shear == "d" else (zj, tj)
            uj = (pr - self.u0) * (1.0 / self.hu)
            A, W, side_u, ok = self.curves(uj.val())
            Xj = (sh - uj.apply(A)) / uj.apply(W)
            D, status = self.ref_derivs(Xj.val(), uj.val(), side_u, ok & (rho > 0))
            S = Jet.from_partials(D, ORDER).compose(Xj, uj)
            if self.carried:
                S = S - lnr * (self.carried * R) if kind == "A" else S + lnr * zj * (self.carried * R)
        return S, status


@dataclass
class Phase:
    name: str
    kind: str            # "A" or "B"
    coord: str           # blend coordinate: "z" (e or T) or "lnrho"
    patches: list
    bands: list          # [(lo, hi)] between consecutive patches
    weight: np.ndarray   # rising transition W(t), Chebyshev coefficients
    ideal_note: str = ""

    def zone(self, rho, z):
        c = np.asarray(z if self.coord == "z" else np.log(rho), float)
        zone = np.zeros(c.shape, int)
        for i, (lo, hi) in enumerate(self.bands):
            zone = np.where(c > lo, 2 * i + 1, zone)
            zone = np.where(c >= hi, 2 * i + 2, zone)
        return zone

    def weight_jet(self, i, rho, z):
        lo, hi = self.bands[i]
        cj = Jet.var(z, 1, ORDER) if self.coord == "z" else Jet.var(rho, 0, ORDER).log()
        tau = (cj - lo) * (2.0 / (hi - lo)) - 1.0
        up = [cheb.val1(self.weight, tau.val(), k) for k in range(4)]
        return 1.0 - tau.apply(up)

    def jet(self, rho, z):
        rho, z = np.broadcast_arrays(np.asarray(rho, float), np.asarray(z, float))
        rho, z = rho.ravel().copy(), z.ravel().copy()
        n = rho.size
        with np.errstate(invalid="ignore", divide="ignore"):
            zone = self.zone(np.where(rho > 0, rho, np.nan), z)
        out = Jet.zeros(ORDER, n)
        out.c[:] = np.nan
        status = np.full(n, INVALID)
        for k, P in enumerate(self.patches):
            m = zone == 2 * k
            if m.any():
                J, st = P.jet(self.kind, rho[m], z[m])
                out.c[:, :, m], status[m] = J.c, st
        for i in range(len(self.bands)):
            m = zone == 2 * i + 1
            if m.any():
                J1, s1 = self.patches[i].jet(self.kind, rho[m], z[m])
                J2, s2 = self.patches[i + 1].jet(self.kind, rho[m], z[m])
                om = self.weight_jet(i, rho[m], z[m])
                out.c[:, :, m] = (J2 + om * (J1 - J2)).c
                status[m] = np.maximum(s1, s2)
        bad = ~(np.isfinite(rho) & np.isfinite(z) & (rho > 0))
        status[bad] = INVALID
        return out, status


# -------------------------------------------------------------------- properties (T3 D3.1, D4.1)
def _finish(out, status):
    with np.errstate(invalid="ignore"):
        bad = ~(np.isfinite(out["T"]) & np.isfinite(out["p"]) & np.isfinite(out["c2"])
                & (out["T"] > 0) & (out["c2"] > 0))
    status = np.where(bad, INVALID, status)
    for k in out:
        out[k] = np.where(status == INVALID, np.nan, out[k])
    out["status"] = status
    return out


def props_A(ph: Phase, rho, e):
    S, status = ph.jet(rho, e)
    rho = np.broadcast_to(np.asarray(rho, float), S.val().shape)
    e = np.broadcast_to(np.asarray(e, float), S.val().shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        rj, ej = Jet.var(rho, 0, ORDER), Jet.var(e, 1, ORDER)
        Sr, Se = S.deriv(0), S.deriv(1)
        T = Se.recip()
        p = -(rj * rj) * Sr * T
        c2 = p.deriv(0) + p * p.deriv(1) / (rj * rj)
        g = ej + p / rj - T * S
        out = dict(T=T.val(), p=p.val(), s=S.val(), e=e.copy(), g=g.val(), c2=c2.val(), cv=1.0 / T.d(0, 1),
                   T_r=T.d(1, 0), T_e=T.d(0, 1), p_r=p.d(1, 0), p_e=p.d(0, 1), g_r=g.d(1, 0), g_e=g.d(0, 1),
                   c2_r=c2.d(1, 0), c2_e=c2.d(0, 1), pot=S.val())
    return _finish(out, status)


def props_B_rhoT(ph: Phase, rho, T):
    F, status = ph.jet(rho, T)
    rho = np.broadcast_to(np.asarray(rho, float), F.val().shape)
    T = np.broadcast_to(np.asarray(T, float), F.val().shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        rj, Tj = Jet.var(rho, 0, ORDER), Jet.var(T, 1, ORDER)
        p = rj * rj * F.deriv(0)
        s = -F.deriv(1)
        e = F + Tj * s
        cv = e.deriv(1)
        c2 = p.deriv(0) + Tj * p.deriv(1) * p.deriv(1) / (rj * rj * cv)
        g = F + p / rj
        cv0, er = cv.val(), e.d(1, 0)
        out = dict(T=T.copy(), p=p.val(), s=s.val(), e=e.val(), g=g.val(), c2=c2.val(), cv=cv0, pot=F.val(),
                   T_r=-er / cv0, T_e=1 / cv0, p_r=p.d(1, 0) - p.d(0, 1) * er / cv0, p_e=p.d(0, 1) / cv0,
                   c2_r=c2.d(1, 0) - c2.d(0, 1) * er / cv0, c2_e=c2.d(0, 1) / cv0)
        out["g_r"] = out["p_r"] / rho - out["s"] * out["T_r"]
        out["g_e"] = out["p_e"] / rho - out["s"] * out["T_e"]
    return _finish(out, status)


def props_B(ph: Phase, rho, e, T0, itmax=40, halvings=8):
    """Inner Newton for T(rho, e) on the C^3 surrogate (T3 D10.4): no clipping; a step that lands
    on an invalid state or c_v <= 0 is halved (at most `halvings` times); not converged -> invalid.
    Convergence: |e_B - e| <= 1e-13 (|e| + c_v T), the rounding-level inner tolerance of T3 D10.4."""
    rho, e = np.broadcast_arrays(np.asarray(rho, float), np.asarray(e, float))
    T = np.array(np.broadcast_to(T0, rho.shape), float)
    its = np.zeros(rho.shape, int)
    tol = 1e-13

    def usable(pr):
        with np.errstate(invalid="ignore"):
            return (pr["status"] != INVALID) & (pr["cv"] > 0)

    pr = props_B_rhoT(ph, rho, T)
    dead = ~usable(pr)
    done = np.zeros(rho.shape, bool)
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
        prn = props_B_rhoT(ph, rho, Tn)
        for _h in range(halvings):
            bad = act & ~usable(prn)
            if not bad.any():
                break
            step = np.where(bad, 0.5 * step, step)
            Tn = T + step
            prn = props_B_rhoT(ph, rho, Tn)
        bad = act & ~usable(prn)
        dead |= bad
        T = np.where(act & ~bad, Tn, T)
        its += act & ~bad
        pr = props_B_rhoT(ph, rho, T)
    pr["status"] = np.where(dead | ~done, INVALID, pr["status"])
    for k in pr:
        if k != "status":
            pr[k] = np.where(pr["status"] == INVALID, np.nan, pr[k])
    pr["its"] = its
    return pr


def taylor_factor(i: int, j: int) -> float:
    return math.factorial(i) * math.factorial(j)
