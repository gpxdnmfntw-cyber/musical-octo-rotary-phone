"""Prototype Chebyshev surrogates (A) s(rho, e) and (B) f(rho, T) on one
curvilinear patch (helper for the T3 checks; mirrors section 11 of T3).

Patch coordinates.  q = ln rho, z = e (A) or z = T (B).  One coordinate is
affine ("primary"), the other is sheared along smooth boundary curves:

  shear = "q" (liquid band):  y = (z - z0)/hz,  x = (q - a(y)) / w(y)
  shear = "z" (vapour patch): x = (q - q0)/hq,  y = (z - a(x)) / w(x)

a, w are Chebyshev polynomials of the primary coordinate (centre and
half-width of the band).  The fitted function is
    (A)  sigma = s + ideal * R * q          (B)  phi = f - ideal * R * T * q
so that the logarithmic ideal-gas part is carried analytically (ideal = 1 for
the vapour, 0 for the liquid).
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import chebyshev as C

import t3_common as tc

R = tc.R


class Patch:
    def __init__(self, kind, shear, prim_lo, prim_hi, a_coef, w_coef, ideal):
        self.kind = kind            # "A" or "B"
        self.shear = shear          # "q" or "z"
        self.u0 = 0.5 * (prim_lo + prim_hi)
        self.hu = 0.5 * (prim_hi - prim_lo)
        self.a = np.asarray(a_coef)
        self.w = np.asarray(w_coef)
        self.ideal = float(ideal)
        self.c = None

    # -- geometry -----------------------------------------------------------
    def to_phys(self, x, y):
        """(x, y) in [-1,1]^2 -> (q, z)."""
        if self.shear == "q":
            u = y
            t = C.chebval(u, self.a) + x * C.chebval(u, self.w)
            return t, self.u0 + self.hu * u
        u = x
        t = C.chebval(u, self.a) + y * C.chebval(u, self.w)
        return self.u0 + self.hu * u, t

    def to_ref(self, q, z):
        if self.shear == "q":
            u = (z - self.u0) / self.hu
            return (q - C.chebval(u, self.a)) / C.chebval(u, self.w), u
        u = (q - self.u0) / self.hu
        return u, (z - C.chebval(u, self.a)) / C.chebval(u, self.w)

    # -- fit ----------------------------------------------------------------
    def fit(self, n, potential):
        """Interpolate potential(q, z) on the (n+1)^2 tensor CGL grid."""
        x = tc.cgl(n)
        X, Y = np.meshgrid(x, x, indexing="ij")
        q, z = self.to_phys(X, Y)
        self.c = tc.interp2(potential(q, z), x, x)
        return self

    # -- 2-jet in (q, z) ----------------------------------------------------
    def jet(self, q, z):
        """psi, psi_q, psi_z, psi_qq, psi_qz, psi_zz of the fitted function.

        Outside [-1,1]^2 the polynomial is NOT evaluated; it is replaced by the
        clamped second-order Taylor extension (D10.1), which is C^2 and grows
        only quadratically.
        """
        x, y = self.to_ref(q, z)
        c = self.c
        xc, yc = np.clip(x, -1.0, 1.0), np.clip(y, -1.0, 1.0)
        dx, dy = x - xc, y - yc
        D = [[tc.val2(tc.der2(c, i, j), xc, yc) for j in range(3)] for i in range(3)]
        fac = (1.0, 1.0, 0.5)

        def ext(a_, b_):
            return sum(D[i][j] * dx ** (i - a_) * dy ** (j - b_) * fac[i - a_] * fac[j - b_]
                       for i in range(a_, 3) for j in range(b_, 3))

        S, Sx, Sy, Sxx, Sxy, Syy = ext(0, 0), ext(1, 0), ext(0, 1), ext(2, 0), ext(1, 1), ext(0, 2)
        if self.shear == "z":            # swap roles: sheared coordinate is y
            x, y = y, x
            Sx, Sy, Sxx, Syy = Sy, Sx, Syy, Sxx
        # now: sheared reference coordinate X = x, primary reference coordinate u = y
        u = y
        a1, a2 = C.chebval(u, C.chebder(self.a)), C.chebval(u, C.chebder(self.a, 2))
        w0 = C.chebval(u, self.w)
        w1, w2 = C.chebval(u, C.chebder(self.w)), C.chebval(u, C.chebder(self.w, 2))
        xt = 1.0 / w0
        xu = -(a1 + x * w1) / w0
        xtu = -w1 / w0 ** 2
        xuu = -(a2 + x * w2 + 2 * xu * w1) / w0
        Pt = Sx * xt
        Pu = (Sx * xu + Sy) / self.hu
        Ptt = Sxx * xt ** 2
        Ptu = (Sxx * xt * xu + Sxy * xt + Sx * xtu) / self.hu
        Puu = (Sxx * xu ** 2 + 2 * Sxy * xu + Syy + Sx * xuu) / self.hu ** 2
        if self.shear == "q":            # t = q, u = z
            return S, Pt, Pu, Ptt, Ptu, Puu
        return S, Pu, Pt, Puu, Ptu, Ptt   # t = z, u = q

    # -- thermodynamics -----------------------------------------------------
    def props_A(self, rho, e):
        q = np.log(rho)
        sg, sg_q, s_e, s_qq, s_qe, s_ee = self.jet(q, e)
        s = sg - self.ideal * R * q
        s_q = sg_q - self.ideal * R
        T = 1.0 / s_e
        p = -rho * s_q * T
        s_r, s_rr, s_re = s_q / rho, (s_qq - s_q) / rho ** 2, s_qe / rho
        c2 = 2 * p / rho - rho ** 2 / s_e ** 3 * (s_e ** 2 * s_rr - 2 * s_e * s_r * s_re + s_r ** 2 * s_ee)
        cv = -s_e ** 2 / s_ee
        return dict(T=T, p=p, s=s, c2=c2, cv=cv, g=e + p / rho - T * s, e=e, pot=s)

    def props_B_rhoT(self, rho, T):
        q = np.log(rho)
        ph, ph_q, ph_T, ph_qq, ph_qT, ph_TT = self.jet(q, T)
        f = ph + self.ideal * R * T * q
        f_q = ph_q + self.ideal * R * T
        f_T = ph_T + self.ideal * R * q
        f_qT = ph_qT + self.ideal * R
        p = rho * f_q
        cv = -T * ph_TT
        p_T = rho * f_qT
        c2 = f_q + ph_qq + T * p_T ** 2 / (rho ** 2 * cv)
        return dict(T=T, p=p, s=-f_T, e=f - T * f_T, c2=c2, cv=cv, g=f + p / rho, pot=f)

    def z_bounds(self, q):
        """Range of the second variable (e or T) covered by the patch at given q."""
        if self.shear == "q":
            return self.u0 - self.hu, self.u0 + self.hu
        u = (q - self.u0) / self.hu
        a, w = C.chebval(u, self.a), C.chebval(u, self.w)
        return a - w, a + w

    def props_B(self, rho, e, T0, tol=1e-13, itmax=50):
        """Inner Newton for T(rho, e), iterates projected onto the patch.

        Returns the properties and the iteration count.  The projection is
        essential: a degree-N polynomial evaluated even slightly outside
        [-1, 1] grows like T_N and destroys the iteration (section 10).
        """
        lo, hi = self.z_bounds(np.log(rho))
        T = np.clip(np.array(np.broadcast_to(T0, np.shape(rho)), float), lo, hi)
        its = np.zeros(np.shape(rho), int)
        active = np.ones(np.shape(rho), bool)
        for _ in range(itmax):
            pr = self.props_B_rhoT(rho, T)
            r = pr["e"] - e
            active = np.abs(r) > tol * (np.abs(e) + pr["cv"] * T)
            if not active.any():
                break
            T = np.clip(np.where(active, T - r / pr["cv"], T), lo, hi)
            its += active
        pr = self.props_B_rhoT(rho, T)
        pr["its"] = its
        return pr


def fit_curve(u, t, deg):
    """Least-squares Chebyshev fit t(u), u in [-1, 1]."""
    return C.chebfit(u, t, deg)


# ---------------------------------------------------------------------------
# Patch definitions used by the checks
# ---------------------------------------------------------------------------
LIQ = dict(T_lo=300.0, T_hi=600.0, dp_tension=4e6, p_hi=25e6)
VAP = dict(rho_lo=0.5, rho_hi=50.0, T_hi=700.0, S=1.05)


def liquid_patch(kind):
    """Region-1 band  p_sat(T) - 4 MPa <= p <= 25 MPa,  300 K <= T <= 600 K (approximately)."""
    Ts = np.linspace(LIQ["T_lo"] - 8.0, LIQ["T_hi"] + 8.0, 400)
    lo = tc.region1(tc.psat(Ts) - LIQ["dp_tension"], Ts)
    hi = tc.region1(LIQ["p_hi"], Ts)
    if kind == "B":
        z_lo, z_hi = LIQ["T_lo"], LIQ["T_hi"]
        zl, zh = Ts, Ts
    else:
        z_lo = float(tc.region1(tc.psat(LIQ["T_lo"]), LIQ["T_lo"])["e"])
        z_hi = float(tc.region1(tc.psat(LIQ["T_hi"]), LIQ["T_hi"])["e"])
        zl, zh = lo["e"], hi["e"]
    sc = lambda z: (z - 0.5 * (z_lo + z_hi)) / (0.5 * (z_hi - z_lo))
    ql = fit_curve(sc(zl), np.log(lo["rho"]), 14)
    qh = fit_curve(sc(zh), np.log(hi["rho"]), 14)
    return Patch(kind, "q", z_lo, z_hi, 0.5 * (ql + qh), 0.5 * (qh - ql), ideal=0)


def vapour_patch(kind):
    """Region-2 (eq. 15) patch: 0.5 <= rho <= 50 kg/m3, from 5 % supersaturation up to 700 K."""
    Ts = np.linspace(330.0, 600.0, 500)
    lo = tc.region2(VAP["S"] * tc.psat(Ts), Ts)
    q = np.log(lo["rho"])
    q_lo, q_hi = np.log(VAP["rho_lo"]), np.log(VAP["rho_hi"])
    m = (q > q_lo - 0.4) & (q < q_hi + 0.4)
    sc = lambda qq: (qq - 0.5 * (q_lo + q_hi)) / (0.5 * (q_hi - q_lo))
    if kind == "B":
        zl = fit_curve(sc(q[m]), Ts[m], 14)
        zh = np.zeros_like(zl)
        zh[0] = VAP["T_hi"]
    else:
        zl = fit_curve(sc(q[m]), lo["e"][m], 14)
        qq = np.linspace(q_lo - 0.2, q_hi + 0.2, 200)
        top = tc.invert_rho_T("2", np.exp(qq), VAP["T_hi"], np.exp(qq) * R * VAP["T_hi"])
        zh = fit_curve(sc(qq), top["e"], 14)
    return Patch(kind, "z", q_lo, q_hi, 0.5 * (zl + zh), 0.5 * (zh - zl), ideal=1)


def reference(phase, kind, q, z):
    """Exact IF97 state at (q = ln rho, z) with z = e (A) or T (B)."""
    rho = np.exp(q)
    reg = "1" if phase == "liq" else "2"

    def at_T(T):
        p0 = 30e6 * np.ones_like(rho) if phase == "liq" else rho * R * T * 0.9
        return tc.invert_rho_T(reg, rho, T, p0)

    if kind == "B":
        st = at_T(z)
    else:
        # nested solve e(rho, T) = z (slope c_v), then a polishing 2x2 Newton
        T = (273.15 + z / 4300.0) if phase == "liq" else np.full_like(rho, 520.0)
        for _ in range(40):
            st = at_T(T)
            r = st["e"] - z
            if np.max(np.abs(r) / (np.abs(z) + st["cv"] * T)) < 1e-10:
                break
            T = T - r / st["cv"]
        st = tc.invert_rho_e(reg, rho, z, st["p"], st["T"])
        assert np.max(np.abs(st["e"] - z) / (np.abs(z) + st["cv"] * st["T"])) < 1e-11
    assert np.max(np.abs(st["v"] * rho - 1.0)) < 1e-11, "reference inversion failed"
    return st


def make_patch(phase, kind):
    return liquid_patch(kind) if phase == "liq" else vapour_patch(kind)


def potential(phase, kind, patch):
    def fn(q, z):
        st = reference(phase, kind, q, z)
        if kind == "A":
            return st["s"] + patch.ideal * R * q
        return st["f"] - patch.ideal * R * z * q
    return fn
