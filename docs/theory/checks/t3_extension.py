"""T3 check: evaluation outside the table (section 10 of T3).

 1. Reproduces the defect of the first version of this chapter (review of PR #20,
    B1): the band curves a(u), w(u) were evaluated outside their range, w has a
    real root at u = 1.48, and the surrogate has a pole on the line e = 1.817 MJ/kg
    with T < 0 and c^2 < 0 in front of it.
 2. D10.1 / P10.2 / P10.3 as now defined: no stored series is evaluated outside
    [-1, 1]; band curves and potential are continued by Chebyshev series on the
    declared intervals [0, d_max]; beyond them the state is INVALID.  Tested along
    every direction out of every patch (4 edges and 4 corners, both candidates):
    finite, bounded by the l1 norm of the extension coefficients, C^3 across the
    edge, positive band width, INVALID past d_max, and no number without a flag.
 3. Status semantics for (A) and for the inner Newton of (B).
"""
import numpy as np
import sympy as sp
from numpy.polynomial import chebyshev as C

import t3_common as tc
import t3_surrogate as ts

chk = tc.Check("t3_extension")
rng = np.random.default_rng(5)

# --- 0. the jet algebra used for all chain rules -------------------------------
x0, y0 = rng.uniform(1, 2, 6), rng.uniform(1, 2, 6)
X, Y = ts.Jet.var(x0, 0), ts.Jet.var(y0, 1)
fj = (X * Y).log() / (X + Y * Y) - 1.0 / (X * X * Y)
a_, b_ = sp.symbols("a b", positive=True)
ex = sp.log(a_ * b_) / (a_ + b_ * b_) - 1 / (a_ * a_ * b_)
worst = 0.0
for i in range(4):
    for j in range(4 - i):
        d = sp.lambdify((a_, b_), sp.diff(ex, a_, i, b_, j))(x0, y0)
        worst = max(worst, float(np.max(np.abs(fj.v(i, j) - d) / np.abs(d))))
chk.ok(worst < 1e-12, f"truncated Taylor algebra: all 10 partial derivatives up to order 3 of a test expression agree "
                      f"with sympy to {worst:.1e}")

# --- 1. the defect of the first version -----------------------------------------
Ts = np.linspace(292.0, 608.0, 400)
lo, hi = tc.region1(tc.psat(Ts) - 4e6, Ts), tc.region1(25e6, Ts)
z_lo, z_hi = ts.e_sat_liq(300.0), ts.e_sat_liq(600.0)
sc = lambda z: (z - 0.5 * (z_lo + z_hi)) / (0.5 * (z_hi - z_lo))
ql, qh = C.chebfit(sc(lo["e"]), np.log(lo["rho"]), 14), C.chebfit(sc(hi["e"]), np.log(hi["rho"]), 14)
a_old, w_old = 0.5 * (ql + qh), 0.5 * (qh - ql)
u0, hu = 0.5 * (z_lo + z_hi), 0.5 * (z_hi - z_lo)
LEG = ts.Patch("legacy", "A", "log", "d", z_lo, z_hi, a_old, w_old, ideal=0)
LEG.fit(20, ts.potential(LEG, "1"))


def old_props_A(rho, e):
    """First version: reference coordinates clamped, band curves NOT (the bug)."""
    q, c = np.log(rho), LEG.c
    u = (e - u0) / hu
    x = (q - C.chebval(u, a_old)) / C.chebval(u, w_old)
    xc, yc = np.clip(x, -1, 1), np.clip(u, -1, 1)
    dx, dy = x - xc, u - yc
    D = [[tc.val2(tc.der2(c, i, j), xc, yc) for j in range(3)] for i in range(3)]
    fac = (1.0, 1.0, 0.5)
    ext = lambda a, b: sum(D[i][j] * dx ** (i - a) * dy ** (j - b) * fac[i - a] * fac[j - b]
                           for i in range(a, 3) for j in range(b, 3))
    S, Sx, Sy, Sxx, Sxy, Syy = ext(0, 0), ext(1, 0), ext(0, 1), ext(2, 0), ext(1, 1), ext(0, 2)
    a1, a2 = C.chebval(u, C.chebder(a_old)), C.chebval(u, C.chebder(a_old, 2))
    w0, w1, w2 = C.chebval(u, w_old), C.chebval(u, C.chebder(w_old)), C.chebval(u, C.chebder(w_old, 2))
    xt, xu, xtu = 1 / w0, -(a1 + x * w1) / w0, -w1 / w0 ** 2
    xuu = -(a2 + x * w2 + 2 * xu * w1) / w0
    s_q, s_e = Sx * xt, (Sx * xu + Sy) / hu
    s_qq, s_qe = Sxx * xt ** 2, (Sxx * xt * xu + Sxy * xt + Sx * xtu) / hu
    s_ee = (Sxx * xu ** 2 + 2 * Sxy * xu + Syy + Sx * xuu) / hu ** 2
    T = 1 / s_e
    p = -rho * s_q * T
    s_r, s_rr, s_re = s_q / rho, (s_qq - s_q) / rho ** 2, s_qe / rho
    c2 = 2 * p / rho - rho ** 2 / s_e ** 3 * (s_e ** 2 * s_rr - 2 * s_e * s_r * s_re + s_r ** 2 * s_ee)
    return dict(T=T, p=p, c2=c2, x=x, u=u)


roots = [r.real for r in C.chebroots(w_old) if abs(r.imag) < 1e-9 and 1 < abs(r.real) < 3]
e_pole = u0 + hu * min(r for r in roots if r > 1)
chk.ok(abs(min(r for r in roots if r > 1) - 1.482) < 5e-3 and abs(e_pole - 1.81706e6) < 1e3,
       f"first version: the fitted band half-width w(u) has a real root at u = {min(r for r in roots if r > 1):.3f}, "
       f"i.e. on the line e = {e_pole / 1e3:.2f} kJ/kg (reviewer: u = 1.482, e = 1817.06 kJ/kg)")
print("  first version at rho = 600 kg/m3 (band curves evaluated outside [-1,1]) vs present definition on the same patch:")
print("      e [kJ/kg]     old: x         T [K]      p [MPa]      c2      |  now (same patch): status")
old = {}
LT = ts.Table("A", [LEG])
for e in (1797.06e3, 1816.86e3, 1817.26e3):
    o = old_props_A(np.array([600.0]), np.array([e]))
    n = LT.props(np.array([600.0]), np.array([e]))
    old[e] = (float(o["T"][0]), float(o["p"][0]), float(o["c2"][0]), int(n["status"][0]), float(n["T"][0]))
    print(f"      {e / 1e3:8.2f}    {float(o['x'][0]):+8.1f}   {old[e][0]:+10.3g}   {old[e][1] / 1e6:+9.3g}   {old[e][2]:+9.2g}   |  "
          f"{ts.STATUS[old[e][3]]}, T = {old[e][4]}")
chk.ok(abs(old[1797.06e3][0] + 333) < 2 and old[1797.06e3][2] < 0 and abs(old[1797.06e3][1] / 1e6 + 107.7) < 1
       and old[1816.86e3][1] < 0 < old[1817.26e3][1] and old[1816.86e3][0] < 0 < old[1817.26e3][0],
       "first version reproduced: T = -333 K, p = -107.7 MPa, c^2 < 0 at e = 1797.06 kJ/kg, and T, p change sign "
       "across the pole between 1816.86 and 1817.26 kJ/kg")
chk.ok(all(v[3] == ts.INVALID and np.isnan(v[4]) for v in old.values()),
       f"present definition on the same patch: these states (u = 1.45..1.48 > 1 + d_max = {1 + LEG.du:.3f}) are INVALID; "
       "no number is returned")
es = np.linspace(z_hi, z_hi + 3 * hu, 6001)
pr = LT.props(np.full_like(es, 600.0), es)
val = pr["status"] != ts.INVALID
chk.ok(np.all(pr["T"][val] > 0) and np.all(pr["c2"][val] > 0) and np.all(np.isnan(pr["T"][~val]))
       and np.all(np.diff(val.astype(int)) <= 0),
       f"scan rho = 600 kg/m3, e from the patch top to 3 half-ranges beyond (across the former pole): "
       f"{val.sum()} states extended with T > 0, c^2 > 0, then {(~val).sum()} INVALID without numbers; "
       "no pole, no sign change, no re-entry")

# --- the same states on the present tables --------------------------------------
tabs = {k: ts.build(k, ts.DEGREES[k]) for k in "AB"}
st3 = tc.invert_e_r3(np.array([600.0]), np.array([1797.06e3]), np.array([640.0]))
row, okc = [], True
for k in "AB":
    pr = ts.evaluate(tabs[k]["liq"], st3["rho"], st3["e"], st3["T"] + 2.0)
    okc &= pr["status"][0] == ts.INVALID and bool(np.isnan(pr["T"][0])) and bool(np.isnan(pr["p"][0]))
    row.append(f"({k}) {ts.STATUS[int(pr['status'][0])]}")
chk.ok(okc, f"present liquid tables at rho = 600 kg/m3, e = 1797.06 kJ/kg (physically a region-3 state at T = {st3['T'][0]:.1f} K, "
            f"p = {st3['p'][0] / 1e6:.1f} MPa, far outside the claimed domain T <= 650 K, p <= 25 MPa): " + "; ".join(row)
            + "; no number returned")
print("  states of the review's table (inside region 1, formerly in the extension):")
okc = True
for T, p in ((285.0, 1e6), (275.0, 1e6), (620.0, 20e6)):
    st = tc.region1(p, T)
    row = []
    for k in "AB":
        pr = ts.evaluate(tabs[k]["liq"], st["rho"], st["e"], T + 2.0)
        okc &= int(pr["status"]) == ts.IN_TABLE and abs(float(pr["T"]) - T) < 0.1 and abs(float(pr["p"]) - p) < 5e4
        row.append(f"({k}) {ts.STATUS[int(pr['status'])]}: T {float(pr['T']):.4f} K, p {float(pr['p']) / 1e6:.5f} MPa, "
                   f"c2 error {float(pr['c2'] / st['c2'] - 1):+.1e}")
    print(f"      {T:.0f} K, {p / 1e6:.0f} MPa:  " + ";  ".join(row))
chk.ok(okc, "285 K / 1 MPa, 275 K / 1 MPa and 620 K / 20 MPa are in_table for both candidates (620 K lies in the "
            "region-1/region-3 transition band, where the deviation is the inter-equation mismatch)")

# --- 2. every direction out of every patch --------------------------------------
FR = np.array([0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 0.999])
EPS = 1e-7
print("  exit sweep: 4 edges + 4 corners per patch, rays to d_max; counts of EXTENDED / INVALID (T <= 0 or c^2 <= 0)")
print("      cand patch  d_max(X)  d_max(u)   w_ext/w(edge) >=   extended  invalid   max rel. jump (<= 3rd deriv.)   max |S_ext|/l1")
all_ok = dict(finite=True, bound=True, cont=True, width=True, beyond=True, flag=True)
worst_jump, n_ext, n_inv = 0.0, 0, 0
for k in "AB":
    for name in ts.LAYOUT:
        P = tabs[k][name]
        tab1 = ts.Table(k, [P])
        jump_p, bnd_p, ext_p, inv_p, wr_p = 0.0, 0.0, 0, 0, np.inf
        for sx in (-1, 0, 1):
            for su in (-1, 0, 1):
                if sx == 0 and su == 0:
                    continue
                t = np.linspace(-0.9, 0.9, 9)
                bx = np.full(9, float(sx)) if sx else t
                bu = np.full(9, float(su)) if su else t
                # (a) rays inside the declared intervals
                Xr = (bx[:, None] + sx * FR[None, :] * P.dX).ravel()
                ur = (bu[:, None] + su * FR[None, :] * P.du).ravel()
                rho, z = P.to_phys_ext(Xr, ur)
                J, st = P.jet(rho, z)
                A, W, side_u, okk = P._curves(ur)
                D, _ = P._ref_derivs(Xr, ur, side_u, okk)
                all_ok["finite"] &= bool(np.all(st == ts.EXTENDED) and np.all(np.isfinite(J.c)))
                bnd_p = max(bnd_p, float(np.max(np.abs(D[0][0])) / np.abs(P.piece[sx, su]).sum()))
                edge_w = np.where(ur > 0, C.chebval(1.0, P.w), C.chebval(-1.0, P.w)) if su else W[0]
                wr_p = min(wr_p, float(np.min(W[0] / edge_w)))
                pr = tab1.props(rho, z)
                ext_p += int((pr["status"] == ts.EXTENDED).sum())
                inv_p += int((pr["status"] == ts.INVALID).sum())
                with np.errstate(invalid="ignore"):
                    all_ok["flag"] &= bool(np.all((pr["status"] == ts.EXTENDED) == (pr["T"] > 0) & (pr["c2"] > 0))
                                           and np.all(np.isnan(pr["T"][pr["status"] == ts.INVALID])))
                # (b) C^3 across the edge: jets just inside and just outside
                ji, si = P.jet(*P.to_phys_ext(bx - sx * EPS * P.dX, bu - su * EPS * P.du))
                jo, so = P.jet(*P.to_phys_ext(bx + sx * EPS * P.dX, bu + su * EPS * P.du))
                all_ok["finite"] &= bool(np.all(si == ts.IN_TABLE) and np.all(so == ts.EXTENDED))
                for i in range(4):
                    for j in range(4 - i):
                        scale = np.max(np.abs(ji.c[i, j])) + 1e-300
                        jump_p = max(jump_p, float(np.max(np.abs(jo.c[i, j] - ji.c[i, j])) / scale))
                # (c) past the declared interval
                Xb, ub = bx + sx * 1.02 * P.dX, bu + su * 1.02 * P.du
                Ab, Wb, _, okb = P._curves(ub)
                if su:
                    all_ok["beyond"] &= bool(not okb.any() and np.all(np.isnan(Wb[0])))
                else:
                    rb, zb = P.to_phys_ext(Xb, ub)
                    prb = tab1.props(rb, zb)
                    all_ok["beyond"] &= bool(np.all(prb["status"] == ts.INVALID) and np.all(np.isnan(prb["T"])))
        all_ok["bound"] &= bnd_p <= 1.0 + 1e-12
        all_ok["width"] &= wr_p >= 0.5
        all_ok["cont"] &= jump_p < 1e-3
        worst_jump = max(worst_jump, jump_p)
        n_ext, n_inv = n_ext + ext_p, n_inv + inv_p
        print(f"       {k}   {name}    {P.dX:5.2f}     {P.du:6.4f}        {wr_p:6.3f}          {ext_p:5d}    {inv_p:5d}"
              f"          {jump_p:8.1e}                   {bnd_p:6.3f}")
chk.ok(all_ok["finite"], "D10.1: along all 8 exit directions of all 12 patches every state inside the declared "
                         "extension intervals is EXTENDED with a finite 3-jet of the potential")
chk.ok(all_ok["bound"], "P10.2: |S_ext| <= sum of |Chebyshev coefficients| of the extension piece (no growth beyond the stored data)")
chk.ok(all_ok["cont"], f"P10.2: value and all derivatives up to order 3 of the potential in (rho, z) are continuous across "
                       f"every edge and corner (largest relative jump over a step of 2e-7 d_max: {worst_jump:.1e})")
chk.ok(all_ok["width"], "P10.3: the extended band half-width stays >= 0.5 w(edge) > 0 on every declared interval "
                        "(the reference map has no pole)")
chk.ok(all_ok["beyond"], "past the declared interval (1.02 d_max in every direction) the state is INVALID and no "
                         "stored series is evaluated")
chk.ok(all_ok["flag"], f"status flag: EXTENDED iff T > 0 and c^2 > 0 ({n_ext} states); the {n_inv} extension states with "
                       "T <= 0 or c^2 <= 0 are INVALID and return no number")
for k in "AB":
    for name in ts.LAYOUT:
        P = tabs[k][name]
        for s in (-1, 1):
            cw = P.curve_ext[s][1]
            dd = np.linspace(-1, 1, 2001)
            all_ok["width"] &= bool(np.min(C.chebval(dd, cw)) >= cw[0] - np.sum(np.abs(cw[1:])) - 1e-12
                                    and cw[0] - np.sum(np.abs(cw[1:])) >= 0.5 * C.chebval(s, P.w))
chk.ok(all_ok["width"], "P10.3 gate c_0 - sum_{k>=1} |c_k| >= 0.5 w(+-1) holds for all 24 band-curve extensions and "
                        "bounds the sampled minimum from below")

# --- 3. status semantics, (A) and the inner Newton of (B) -----------------------
print("  single-patch table L1b (region 1, 430..623.15 K): region-1 states outside its temperature range")
res = {}
for lab, Tr in (("just above (624..630 K)", (624.0, 630.0)), ("just below (410..429 K)", (410.0, 429.0)),
                ("far below (380..400 K)", (380.0, 400.0))):
    Tq = rng.uniform(*Tr, 300)
    st = tc.region1(rng.uniform(17e6, 24e6, 300), Tq)
    row = []
    for k in "AB":
        pr = ts.evaluate(ts.Table(k, [tabs[k]["L1b"]]), st["rho"], st["e"], Tq + 1.0)
        v = pr["status"] != ts.INVALID
        res[lab, k] = (np.bincount(pr["status"], minlength=3), float(np.nanmax(np.abs(pr["e"] / st["e"] - 1))) if v.any() else 0.0,
                       float(np.nanmax(np.abs(pr["T"] - Tq))) if v.any() else np.nan, bool(np.all(np.isnan(pr["T"][~v]))))
        row.append(f"({k}) in/ext/invalid = {res[lab, k][0]}, max |dT| of the extended states {res[lab, k][2]:.3g} K")
    print(f"      {lab}:  " + ";  ".join(row))
chk.ok(all(r[0][0] == 0 for r in res.values()) and all(r[3] for r in res.values()),
       "outside the patch no state is reported in_table, and every INVALID state carries no number")
chk.ok(all(r[1] < 1e-11 for r in res.values()),
       "(B): an EXTENDED result is a converged solution of e(rho, T) = e on the extension (|e/e_in - 1| < 1e-11), "
       "not a clipped temperature")
chk.ok(all(res["far below (380..400 K)", k][0][2] == 300 for k in "AB"),
       "target temperature beyond the declared interval (u < -1 - d_max): INVALID for both candidates")
chk.finish()
