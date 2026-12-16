"""T3 check: Chebyshev-form blend weights and the 2D partition-of-unity blend
(section 9 of T3: P9.3, D9.4, P9.5, R9.6).

 1. The quintic and septic smoothsteps as exact Chebyshev series (rational
    coefficients), their end conditions and derivative maxima.
 2. The blend as defined in D9.4 on the prototype tables, both candidates, four
    bands: liquid L1a|L1b (own patches, T or e), liquid L1b|R3L (region 1 ->
    region 3), vapour V2a|V2b (own patches, ln rho), vapour V2b|R3V (region 2 ->
    region 3).  C^3 joins at the band ends.
 3. P9.5: exact Hessian identity of the blended potential and the bound
        ||Hess psi_b - (w H1 + (1-w) H2)|| <= 2 |grad w| |grad D| + ||Hess w|| |D|,
    D = psi_1 - psi_2; concavity of rho s in (rho, rho e) (c_v > 0, kappa_T > 0)
    and c^2 > 0 at every state of every blend zone.
 4. R9.6: measured cost of the two transition bands against the owning equation,
    next to the mismatch of the two IF97 equations themselves, and the difference
    between the two candidates' blended fluids.
"""
from fractions import Fraction as Fr

import numpy as np
import sympy as sp
from numpy.polynomial import chebyshev as C

import t3_common as tc
import t3_surrogate as ts

chk = tc.Check("t3_blend")
rng = np.random.default_rng(9)

# --- 1. weights ------------------------------------------------------------------
t, u = sp.symbols("t u")
forms = {"quintic": (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5,
                     [Fr(1, 2), Fr(75, 128), 0, Fr(-25, 256), 0, Fr(3, 256)], ts.W_QUINTIC, 2),
         "septic": (35 * u ** 4 - 84 * u ** 5 + 70 * u ** 6 - 20 * u ** 7,
                    [Fr(1, 2), Fr(1225, 2048), 0, Fr(-245, 2048), 0, Fr(49, 2048), 0, Fr(-5, 2048)], ts.W_SEPTIC, 3)}
consts = {}
for name, (mono, coef, stored, r) in forms.items():
    series = sum(sp.Rational(c.numerator, c.denominator) * sp.chebyshevt(k, t) if c else 0 for k, c in enumerate(coef))
    same = sp.expand(series - mono.subs(u, (t + 1) / 2)) == 0
    ends = series.subs(t, -1) == 0 and series.subs(t, 1) == 1
    flat = all(sp.diff(series, t, m).subs(t, s) == 0 for m in range(1, r + 1) for s in (-1, 1))
    sym = sp.expand(series.subs(t, -t) + series - 1) == 0
    chk.ok(same and ends and flat and sym and np.array_equal(stored, np.array([float(c) for c in coef])),
           f"{name} smoothstep = " + " + ".join(f"({c}) T{k}" for k, c in enumerate(coef) if c)
           + f" exactly; W(-1) = 0, W(1) = 1, W(t) + W(-t) = 1, derivatives 1..{r} vanish at both ends; "
             "stored array equals these rationals")
    tt = np.linspace(-1, 1, 200001)
    consts[name] = [float(np.max(np.abs(C.chebval(tt, C.chebder(stored, m))))) * 2 ** m for m in (1, 2, 3)]
chk.ok(abs(consts["quintic"][0] - 1.875) < 1e-9 and abs(consts["quintic"][1] - 10 / np.sqrt(3)) < 1e-6
       and abs(consts["septic"][0] - 35 / 16) < 1e-9,
       "derivative maxima over a band of width L (|W'| L, |W''| L^2, |W'''| L^3): quintic "
       + ", ".join(f"{v:.4f}" for v in consts["quintic"]) + "; septic " + ", ".join(f"{v:.4f}" for v in consts["septic"]))

# --- 2./3./4. the blend on the tables --------------------------------------------
tabs = {k: ts.build(k, ts.DEGREES[k]) for k in "AB"}
n = 4000


def liquid_states(T_lo, T_hi):
    T = rng.uniform(T_lo, T_hi, n)
    return tc.region1(ts.p_lo_liquid(T) + rng.uniform(0, 1, n) * (ts.P_HI - ts.p_lo_liquid(T)), T)


def vapour_states(r_lo, r_hi, T_hi, T_min=0.0):
    rho = np.exp(rng.uniform(np.log(r_lo), np.log(r_hi), n))
    Tl = np.maximum(ts.vapour_T_low(rho), T_min)
    return ts.reference("2", "B", rho, Tl + rng.uniform(0, 1, n) * (T_hi - Tl))


BANDS = [("liquid L1a|L1b (region 1 | region 1)", "liq", 0, lambda: liquid_states(425.0, 465.0), "1", None),
         ("liquid L1b|R3L (region 1 -> region 3)", "liq", 1, lambda: liquid_states(600.0, ts.T_TOP1), "1", "3"),
         ("vapour V2a|V2b (eq. 15 | eq. 15)", "vap", 0, lambda: vapour_states(3.0, 6.0, ts.T_V_HI), "2", None),
         ("vapour V2b|R3V (eq. 15 -> region 3)", "vap", 1, lambda: vapour_states(100.0, 125.0, 650.0, ts.T_TOP1), "2", "3")]


def hess_rho_s(pr, rho):
    """Hessian of rho*s in (rho, m = rho e) from the outputs (P3.3(4)); also the
    asymmetry of the two expressions for s_ve (a consistency check)."""
    T, p, e = pr["T"], pr["p"], pr["e"]
    see = -pr["T_e"] / T ** 2
    sve = rho ** 2 * pr["T_r"] / T ** 2
    sve2 = pr["p_e"] / T - p * pr["T_e"] / T ** 2
    svv = -rho ** 2 * pr["p_r"] / T + p * rho ** 2 * pr["T_r"] / T ** 2
    v = 1 / rho
    # (1/rho) B^T H B,  B = [[-v, 0], [-e, 1]]
    m11 = (v * v * svv + 2 * v * e * sve + e * e * see) / rho
    m12 = (-v * sve - e * see) / rho
    m22 = see / rho
    return m11, m12, m22, np.max(np.abs(sve - sve2) / np.abs(sve))


print("  blend zones: joins, Hessian identity/bound (P9.5), stability, deviation from the owning equation")
summary, diffAB = {}, {}
for title, phase, ib, sampler, own, other in BANDS:
    st = sampler()
    print(f"  {title}")
    keep = np.ones(n, bool)
    for k in "AB":
        z = st["e"] if k == "A" else st["T"]
        keep &= tabs[k][phase].zone(st["rho"], z) == 2 * ib + 1
    st = {q: v[keep] for q, v in st.items()}
    rho = st["rho"]
    outs = {}
    for k in "AB":
        tab = tabs[k][phase]
        z = st["e"] if k == "A" else st["T"]
        lo, hi = tab.bands[ib]
        # --- C^3 joins at both band ends
        jump = 0.0
        for edge in (lo, hi):
            eps = 1e-7 * (hi - lo)
            if tab.coord == "z":
                ja, _ = tab.jet(rho, np.full_like(rho, edge - eps))
                jb, _ = tab.jet(rho, np.full_like(rho, edge + eps))
            else:
                zz = z if k == "B" else None
                if zz is None:      # (A): keep the states inside both patches while moving rho to the band end
                    zz = ts.reference("2", "B", np.full_like(rho, np.exp(edge)), st["T"])["e"]
                ja, _ = tab.jet(np.full_like(rho, np.exp(edge - eps)), zz)
                jb, _ = tab.jet(np.full_like(rho, np.exp(edge + eps)), zz)
            for i in range(4):
                for j in range(4 - i):
                    jump = max(jump, float(np.nanmax(np.abs(jb.c[i, j] - ja.c[i, j])) / np.nanmax(np.abs(ja.c[i, j]))))
        # --- Hessian identity and bound for the potential in its own variables
        J1, s1 = tab.patches[ib].jet(rho, z)
        J2, s2 = tab.patches[ib + 1].jet(rho, z)
        Jb, sb = tab.jet(rho, z)
        om = tab.weight_jet(ib, rho, z)
        D = J1 - J2
        H = lambda J: np.array([[J.v(2, 0), J.v(1, 1)], [J.v(1, 1), J.v(0, 2)]])
        G = lambda J: np.array([J.v(1, 0), J.v(0, 1)])
        w0 = om.v()
        lhs = H(Jb) - (w0 * H(J1) + (1 - w0) * H(J2))
        rhs = np.einsum("i...,j...->ij...", G(om), G(D)) + np.einsum("i...,j...->ij...", G(D), G(om)) + D.v() * H(om)
        fro = lambda A: np.sqrt(np.sum(A * A, axis=(0, 1)))
        ident = float(np.max(fro(lhs - rhs) / (fro(H(Jb)) + 1e-300)))
        bound = 2 * np.sqrt(np.sum(G(om) ** 2, 0)) * np.sqrt(np.sum(G(D) ** 2, 0)) + fro(H(om)) * np.abs(D.v())
        okb = bool(np.all(fro(lhs) <= bound * (1 + 1e-9) + 1e-9 * fro(H(Jb))))
        pert = float(np.max(fro(lhs) / fro(H(Jb))))
        # --- thermodynamics of the blended table
        pr = ts.evaluate(tab, rho, st["e"], st["T"] + 1.0)
        outs[k] = pr
        m11, m12, m22, asym = hess_rho_s(pr, rho)
        det = m11 * m22 - m12 ** 2
        kT_ratio = pr["dpdrho_T"] / st["dpdrho_T"]
        concave = bool(np.all(m11 < 0) and np.all(m22 < 0) and np.all(det > 0))
        stable = bool(np.all(pr["status"] == ts.IN_TABLE) and np.all(pr["cv"] > 0) and np.all(pr["dpdrho_T"] > 0)
                      and np.all(pr["c2"] > 0) and np.all(np.maximum(s1, s2) == ts.IN_TABLE))
        det_ref = 1.0 / (st["T"] ** 3 * st["cv"] * st["kT"] / rho) * (1 / rho ** 2) * (1 / rho ** 2)
        dev = dict(T=np.max(np.abs(pr["T"] - st["T"])), p=np.max(np.abs(pr["p"] - st["p"])),
                   pr=np.max(np.abs(pr["p"] - st["p"]) / (rho * st["c2"])), c2=np.max(np.abs(pr["c2"] / st["c2"] - 1)),
                   cv=np.max(np.abs(pr["cv"] / st["cv"] - 1)), kT=np.max(np.abs(kT_ratio - 1)),
                   g=np.max(np.abs(pr["g"] - st["g"])), det=(float(np.min(det / det_ref)), float(np.max(det / det_ref))))
        summary[title, k] = dict(jump=jump, ident=ident, okb=okb, concave=concave, stable=stable, dev=dev, asym=asym,
                                 pert=pert)
        print(f"      ({k}) {keep.sum()} states, weight in {'T' if k == 'B' and tab.coord == 'z' else ('e' if tab.coord == 'z' else 'ln rho')}: "
              f"join jump {jump:.1e}; identity residual {ident:.1e}; |Hess psi_b - convex comb.|/|Hess psi_b| <= {pert:.1e} "
              f"(bound {'holds' if okb else 'VIOLATED'}); det H / det H_ref in [{dev['det'][0]:.4f}, {dev['det'][1]:.4f}]")
        print(f"          vs region {own}: |dT| {dev['T']:.2e} K, |dp| {dev['p']:.3g} Pa ({dev['pr']:.1e} rho c2), |dc2|/c2 {dev['c2']:.1e}, "
              f"|dcv|/cv {dev['cv']:.1e}, |d(dp/drho)_T| {dev['kT']:.1e}, |dg| {dev['g']:.2e} J/kg")
    dA, dB = outs["A"], outs["B"]
    diffAB[title] = dict(T=np.max(np.abs(dA["T"] - dB["T"])), pr=np.max(np.abs(dA["p"] - dB["p"]) / (rho * st["c2"])),
                         c2=np.max(np.abs(dA["c2"] / dB["c2"] - 1)), cv=np.max(np.abs(dA["cv"] / dB["cv"] - 1)))
    print(f"      (A) vs (B) on these states: |dT| {diffAB[title]['T']:.2e} K, |dp| {diffAB[title]['pr']:.1e} rho c2, "
          f"|dc2|/c2 {diffAB[title]['c2']:.1e}, |dcv|/cv {diffAB[title]['cv']:.1e}")
    if other:
        o = ts.reference(other, "A", rho, st["e"])
        mm = dict(T=np.max(np.abs(o["T"] - st["T"])), p=np.max(np.abs(o["p"] - st["p"])), c2=np.max(np.abs(o["c2"] / st["c2"] - 1)),
                  cv=np.max(np.abs(o["cv"] / st["cv"] - 1)), kT=np.max(np.abs(o["dpdrho_T"] / st["dpdrho_T"] - 1)),
                  g=np.max(np.abs(o["g"] - st["g"])), s=np.max(np.abs(o["s"] - st["s"])))
        summary[title, "mismatch"] = mm
        print(f"      IF97 mismatch region {other} - region {own} at the same (rho, e): |dT| {mm['T']:.2e} K, |dp| {mm['p']:.3g} Pa, "
              f"|dc2|/c2 {mm['c2']:.1e}, |dcv|/cv {mm['cv']:.1e}, |d(dp/drho)_T| {mm['kT']:.1e}, |dg| {mm['g']:.2e} J/kg, "
              f"|ds| {mm['s']:.3f} J/(kg K)")

S = {key: v for key, v in summary.items() if key[1] in "AB"}
chk.ok(all(v["jump"] < 1e-4 for v in S.values()),
       f"D9.4: value and all derivatives up to order 3 of the blended potential are continuous at both ends of all four "
       f"bands, both candidates (largest relative jump over 2e-7 band widths: {max(v['jump'] for v in S.values()):.1e})")
chk.ok(all(v["ident"] < 1e-9 for v in S.values()),
       "P9.5: Hess psi_b = w H1 + (1-w) H2 + grad w (x) grad D + grad D (x) grad w + D Hess w  (residual "
       f"{max(v['ident'] for v in S.values()):.1e})")
chk.ok(all(v["okb"] for v in S.values()),
       "P9.5: ||Hess psi_b - (w H1 + (1-w) H2)||_F <= 2 |grad w| |grad D| + ||Hess w||_F |D| at every blend-zone state")
chk.ok(all(v["stable"] and v["concave"] for v in S.values()),
       "full-Hessian stability in every blend zone, both candidates: Hess of rho s in (rho, rho e) negative definite "
       "(equivalently c_v > 0 and kappa_T > 0), c^2 > 0, status in_table")
chk.ok(all(v["asym"] < 1e-9 for v in S.values()),
       "the blended tables remain exact potentials: the two expressions for s_ve from the outputs agree "
       f"(Maxwell symmetry, {max(v['asym'] for v in S.values()):.1e})")
own = [v["dev"] for key, v in S.items() if "->" not in key[0]]
chk.ok(all(d["T"] <= ts.TOL["T"] and d["pr"] <= ts.TOL["p"] and d["c2"] <= ts.TOL["c2"] and d["cv"] <= ts.TOL["cv"] for d in own),
       "own-patch blends (L1a|L1b, V2a|V2b) stay within the tolerance table: largest |dT| "
       f"{max(d['T'] for d in own):.1e} K, |dp|/(rho c2) {max(d['pr'] for d in own):.1e}, |dc2|/c2 {max(d['c2'] for d in own):.1e}, "
       f"|dcv|/cv {max(d['cv'] for d in own):.1e}")
tr = {key: v["dev"] for key, v in S.items() if "->" in key[0]}
ok_tr, fac = True, dict(c2=0.0, cv=0.0, kT=0.0)
for key, d in tr.items():
    mm = summary[key[0], "mismatch"]
    for q in fac:
        fac[q] = max(fac[q], d[q] / mm[q])
    ok_tr &= max(d["c2"], d["cv"], d["kT"]) <= 6e-2 and 0.9 < d["det"][0] and d["det"][1] < 1.1
chk.ok(ok_tr and fac["c2"] <= 2 and fac["cv"] <= 2 and fac["kT"] <= 7,
       "R9.6: in the two transition bands the blended tables deviate from the owning equation by at most "
       f"|dc2|/c2 {max(d['c2'] for d in tr.values()):.1e}, |dcv|/cv {max(d['cv'] for d in tr.values()):.1e}, "
       f"|d(dp/drho)_T| {max(d['kT'] for d in tr.values()):.1e} (<= 6 %), i.e. {fac['c2']:.1f} x, {fac['cv']:.1f} x, {fac['kT']:.1f} x "
       "the mismatch of the two IF97 equations in the band; det H stays within [0.9, 1.1] of the owning equation")
k_l, k_v = "liquid L1b|R3L (region 1 -> region 3)", "vapour V2b|R3V (eq. 15 -> region 3)"
down = [v for key, v in diffAB.items() if "->" not in key]
chk.ok(all(v["c2"] < 2 * ts.TOL["c2"] and v["cv"] < 2 * ts.TOL["cv"] for v in down),
       "(A) and (B) are the same fluid within the tolerances where a single IF97 equation is fitted (own-patch blends)")
chk.ok(diffAB[k_v]["c2"] < 1e-4 and diffAB[k_v]["cv"] < 1e-4 and diffAB[k_l]["c2"] > 1e-3 and diffAB[k_l]["cv"] > 1e-3,
       "transition bands: with the weight in ln(rho) (vapour) the two candidates' blended fluids agree to second order "
       f"in the mismatch (|dc2|/c2 {diffAB[k_v]['c2']:.1e}, |dcv|/cv {diffAB[k_v]['cv']:.1e}); with the weight in e for (A) and in T "
       f"for (B) (liquid) they are DIFFERENT fluids at first order (|dc2|/c2 {diffAB[k_l]['c2']:.1e}, |dcv|/cv {diffAB[k_l]['cv']:.1e}, "
       f"|dT| {diffAB[k_l]['T']:.2f} K)")
chk.finish()
