"""T3 check: accuracy of the prototype surrogates (A) s(rho,e) and (B) f(rho,T)
against the tolerance table of section 7, on IDENTICAL states for both candidates.

Patch layout (t3_surrogate.py): liquid L1a, L1b (region 1, 273.16-623.15 K,
p_lo(T)..25 MPa), R3L (region 3, liquid side); vapour V2a, V2b (region 2 eq. 15,
0.004..125 kg/m3, subcooling window .. 700 K), R3V (region 3, vapour side).

 1. convergence with N of every quantity of the tolerance table, including c_v and
    the third-derivative quantity grad(c^2); smallest N meeting ALL rows, per
    patch and candidate (comparison at equal achieved accuracy, section 11);
 2. Chebyshev coefficient tails per direction;
 3. structural consistency on a coarse fit (P3.4);
 4. saturation: g error and T_sat error PAIRED at the same state (P7.3, D7.4),
    in the pure zones, in the transition bands and in region 3;
 5. inner Newton of (B): iteration counts and rejected states (no clipping).
This is preliminary data for the benchmark of section 11, not the benchmark.
"""
import numpy as np
from scipy.optimize import brentq

import t3_common as tc
import t3_surrogate as ts

chk = tc.Check("t3_surrogate_fit")
rng = np.random.default_rng(3)
NS = (8, 12, 16, 20, 24, 28, 32, 36)
KEYS = ("T", "p", "c2", "cv", "gr", "d3")

print(f"  tolerance table: |dT| <= {ts.TOL['T']:g} K, |dp| <= {ts.TOL['p']:g} rho c^2, |dc2|/c2 <= {ts.TOL['c2']:g}, "
      f"|dcv|/cv <= {ts.TOL['cv']:g},")
print(f"                   |dg| <= (s_v - s_l)(T) * {ts.DT_SAT_TARGET * 1e3:g} mK / 2  (= "
      + ", ".join(f"{float(ts.tol_g(T)):.2f}" for T in (300.0, 500.0, 600.0, 623.15))
      + " J/kg at 300, 500, 600, 623.15 K),")
print(f"                   grad(c^2): max(|d(rho dc2/drho)|, |d(cv T dc2/de)|)/c2 <= {ts.TOL['d3']:g}")

# ---------------------------------------------------------------------------
# 1. accuracy on identical states, all rows of the tolerance table
# ---------------------------------------------------------------------------
err, nmin, fits, sets = {}, {}, {}, {}
for name in ts.LAYOUT:
    src = ts.SOURCE[name]
    ref = ts.sample_claimed(name, 9000 if src == "3" else 3000, rng)
    P = {k: ts.make_patch(name, k) for k in "AB"}
    T1 = {k: ts.Table(k, [P[k]]) for k in "AB"}
    # identical states: in the pure zone of this patch for BOTH candidates' tables
    keep = np.ones(ref["rho"].shape, bool)
    for k in "AB":
        z = ref["e"] if k == "A" else ref["T"]
        full = ts.Table(k, [None] * 3, "z", ts.liquid_bands(k)) if name[0] in "LR" and name != "R3V" \
            else ts.Table(k, [None] * 3, "d", ts.vapour_bands())
        keep &= full.zone(ref["rho"], z) % 2 == 0
        X, u = P[k].to_ref(ref["rho"], z)
        keep &= (np.abs(X) <= 1) & (np.abs(u) <= 1)
    ref = {k_: (tuple(a[keep] for a in v) if k_ == "c2_grad" else v[keep]) for k_, v in ref.items()}
    sets[name] = ref
    print(f"  {name} (region {src}): {keep.sum()} common states of {keep.size} sampled (interior, edges, corners);  "
          f"T {ref['T'].min():.2f}..{ref['T'].max():.2f} K,  p {ref['p'].min() / 1e6:.3g}..{ref['p'].max() / 1e6:.3g} MPa,  "
          f"rho {ref['rho'].min():.4g}..{ref['rho'].max():.4g} kg/m3")
    print("      cand  N   |dT| [K]  |dp|/(rho c2)  |dc2|/c2  |dcv|/cv  |dg| [J/kg]  |dg|/tol_g  grad c2   meets  inner its")
    for k in "AB":
        for n in NS:
            P[k].fit(n, ts.potential(P[k]))
            pr = ts.evaluate(T1[k], ref["rho"], ref["e"], ref["T"] + 2.0)
            good = pr["status"] == ts.IN_TABLE          # an under-resolved (B) fit can fail its inner solve
            sub = lambda d: {q: (tuple(x[good] for x in v) if q == "c2_grad" else v[good]) for q, v in d.items()}
            e_ = ts.errors(sub(pr), sub(ref), src)
            e_["its"] = pr["its"][good].mean() if k == "B" else 0.0
            e_["bad"] = int((~good).sum())
            err[name, k, n] = e_
            fits[name, k, n] = P[k].c.copy()
            ok = ts.meets(e_) and e_["bad"] == 0
            if ok and (name, k) not in nmin:
                nmin[name, k] = n
            print(f"       {k}   {n:2d}   {e_['T']:8.1e}   {e_['p']:8.1e}     {e_['c2']:8.1e}  {e_['cv']:8.1e}   "
                  f"{e_['g']:8.1e}    {e_['gr']:8.1e}   {e_['d3']:8.1e}   {'yes' if ok else 'no '}"
                  + (f"    {e_['its']:.2f}" if k == "B" else "")
                  + (f"   ({e_['bad']} states rejected: inner solve failed)" if e_["bad"] else ""))
    chk.ok(keep.sum() >= 1000, f"{name}: both candidates are compared on the same {keep.sum()} states "
                               "(in_table for both, interior + edges + corners)")

chk.ok(all((nm, k) in nmin for nm in ts.LAYOUT for k in "AB"),
       "every patch of both candidates meets ALL rows of the tolerance table (T, p, c^2, c_v, g paired with "
       "T_sat, grad c^2) for some N <= 36")
print("  smallest N meeting every row (equal achieved accuracy), coefficients (N+1)^2:")
tot = {}
for k in "AB":
    tot[k] = sum((nmin[nm, k] + 1) ** 2 for nm in ts.LAYOUT)
    print(f"      ({k}):  " + ",  ".join(f"{nm} N={nmin[nm, k]}" for nm in ts.LAYOUT) + f";  total {tot[k]} coefficients")
chk.ok(all(nmin[nm, k] == ts.DEGREES[k][nm] for nm in ts.LAYOUT for k in "AB"),
       "the degrees used by all other T3 checks (t3_surrogate.DEGREES) are exactly these smallest N")
for nm in ("L1b", "V2b"):
    for k in "AB":
        e8, e24 = err[nm, k, 8], err[nm, k, 24]
        chk.ok(all(e24[q] < 2e-3 * e8[q] for q in ("T", "p", "g")) and e24["c2"] < 1e-2 * e8["c2"],
               f"{nm} ({k}): spectral convergence, N = 8 -> 24 reduces T, p, g errors by > 500 and the c^2 error by > 100")
amp = [err[nm, k, n]["c2"] / err[nm, k, n]["p"] for nm in ("L1b", "V2a", "V2b") for k in "AB" for n in (12, 16, 20)]
chk.ok(min(amp) > 3.0, "second-derivative quantity c^2 is less accurate than first-derivative quantity p at equal N "
                       f"(relative error ratio between {min(amp):.0f} and {max(amp):.0f})")
# noise floor of the third derivatives on the thin liquid band (R6.6): raising N beyond need makes them worse
d3 = {k: [err["L1a", k, n]["d3"] for n in NS] for k in "AB"}
chk.ok(all(d3[k][-1] > 3 * min(d3[k]) for k in "AB"),
       "R6.6 for third derivatives: on the liquid band L1a the grad(c^2) error has a minimum in N and grows "
       f"again ((A): {min(d3['A']):.1e} at N = {NS[int(np.argmin(d3['A']))]}, {d3['A'][-1]:.1e} at N = {NS[-1]}; "
       f"(B): {min(d3['B']):.1e} at N = {NS[int(np.argmin(d3['B']))]}, {d3['B'][-1]:.1e} at N = {NS[-1]})")
r3 = max(err[nm, "B", 12][q] / ts.TOL[q] for nm in ("R3L", "R3V") for q in ts.TOL)
chk.ok(r3 < 1e-2, f"region 3 is native to (B): N = 12 reproduces it to {r3:.1e} of the tolerances "
                  "(the equation is a polynomial of degree 11 in rho apart from the carried logarithm)")

# ---------------------------------------------------------------------------
# 2. coefficient tails per direction (N = 28)
# ---------------------------------------------------------------------------
print("  Chebyshev coefficient tails at N = 28: max |c_ij| over the last 4 degrees / max |c|, sheared (X) and primary (u) direction")
tails = {}
for name in ts.LAYOUT:
    row = []
    for k in "AB":
        c = np.abs(fits[name, k, 28])
        c[0, 0] = 0.0
        tails[name, k] = (c[-4:, :].max() / c.max(), c[:, -4:].max() / c.max())
        row.append(f"({k}) X {tails[name, k][0]:.1e}, u {tails[name, k][1]:.1e}")
    print(f"      {name}:  " + ";   ".join(row))
chk.ok(all(max(v) < 1e-6 for v in tails.values()),
       f"all tails are below 1e-6 of the largest coefficient at N = 28 (largest: {max(max(v) for v in tails.values()):.1e})")

# ---------------------------------------------------------------------------
# 3. structural consistency on a deliberately coarse fit
# ---------------------------------------------------------------------------
P = ts.make_patch("V2b", "A")
P.set_coef(fits["V2b", "A", 8])
tab = ts.Table("A", [P])
ref = sets["V2b"]
rho0, e0 = ref["rho"][500:700], ref["e"][500:700]
pr0 = tab.props(rho0, e0)
h = 1e-4 * rho0
ep, em = e0 + pr0["p"] / rho0 ** 2 * h, e0 - pr0["p"] / rho0 ** 2 * h
c2_fd = (tab.props(rho0 + h, ep)["p"] - tab.props(rho0 - h, em)["p"]) / (2 * h)
d_struct = np.nanmax(np.abs(c2_fd / pr0["c2"] - 1))
d_fit = err["V2b", "A", 8]["c2"]
chk.ok(d_struct < 1e-6 and d_fit > 1e-3,
       f"(A), N = 8: analytic c^2 equals FD isentropic dp/drho of the same surrogate to {d_struct:.1e} "
       f"although the fit error of c^2 is {d_fit:.1e} (consistency is structural, accuracy is not)")
a, b = tab.props(rho0 + h, e0), tab.props(rho0 - h, e0)
gd = np.nanmax(np.abs((a["g"] - b["g"]) - ((a["p"] - b["p"]) / rho0 - pr0["s"] * (a["T"] - b["T"])))
               / np.abs((a["p"] - b["p"]) / rho0))
chk.ok(gd < 1e-6, f"(A), N = 8: Gibbs-Duhem dg = v dp - s dT holds along rho-lines to {gd:.1e} (FD)")
h2 = 1e-5 * rho0
a, b = tab.props(rho0 + h2, e0), tab.props(rho0 - h2, e0)
jac = max(np.nanmax(np.abs((a[q] - b[q]) / (2 * h2) - pr0[q + "_r"]) * rho0 / np.abs(pr0[q])) for q in ("T", "p", "c2"))
jac = max(jac, np.nanmax(np.abs((a["g"] - b["g"]) / (2 * h2) - pr0["g_r"]) * rho0 / pr0["c2"]))
chk.ok(jac < 1e-6, f"(A), N = 8: Jacobian outputs T_rho, p_rho, g_rho and the third-derivative output (c^2)_rho "
                   f"equal central differences of the surrogate (scaled error {jac:.1e})")

# ---------------------------------------------------------------------------
# 4. saturation: g error and T_sat error at the same state
# ---------------------------------------------------------------------------
def tables(deg_of):
    out = {}
    for k in "AB":
        Pk = {}
        for nm in ts.LAYOUT:
            Pk[nm] = ts.make_patch(nm, k)
            Pk[nm].set_coef(fits[nm, k, deg_of(nm, k)])
        out[k] = (ts.Table(k, [Pk["L1a"], Pk["L1b"], Pk["R3L"]], "z", ts.liquid_bands(k)),
                  ts.Table(k, [Pk["V2a"], Pk["V2b"], Pk["R3V"]], "d", ts.vapour_bands()))
    return out


def maxwell12(Pp):
    T4 = brentq(lambda T: float(tc.psat(T)) - Pp, 273.2, 647.0)
    Ts = brentq(lambda T: float(tc.region1(Pp, T)["g"] - tc.region2(Pp, T)["g"]), T4 - 1.0, T4 + 1.0, xtol=1e-12)
    return Ts, tc.region1(Pp, Ts), tc.region2(Pp, Ts)


def surrogate_sat(tabs, k, Pp, L, V):
    zl, zv, zs = (float(L["e"]), float(V["e"]), 1e6) if k == "A" else (float(L["T"]), float(V["T"]), 1e2)
    a, b, res = ts.equilibrium(tabs[k][0].props, tabs[k][1].props, Pp,
                               [np.log(float(L["rho"])), zl / zs, np.log(float(V["rho"])), zv / zs], zs)
    a0, b0 = tabs[k][0].props(float(L["rho"]), zl), tabs[k][1].props(float(V["rho"]), zv)
    if k == "A":
        dgl, dgv = -float(L["T"]) * float(a0["s"] - L["s"]), -float(V["T"]) * float(b0["s"] - V["s"])
    else:
        dgl, dgv = float(a0["pot"] - L["f"]), float(b0["pot"] - V["f"])
    return float(a["T"]), dgl, dgv, res


print("  Saturation (p_l = p_v = P, T_l = T_v, g_l = g_v) of the surrogate pair vs the Maxwell line of regions 1/2,")
print("  pure zones.  dg = -T ds (A) or df (B) at the exact saturation states; prediction (dg_v - dg_l)/(s_v - s_l):")
print("      T_sat [K]  cand  degrees   dg_l [J/kg]  dg_v [J/kg]   tol_g   dT_sat actual [K]  predicted [K]")
ok_pred, ok_tol, worst = True, True, 0.0
coarse = tables(lambda nm, k: 12)
final = tables(lambda nm, k: nmin[nm, k])
for T0 in (280.0, 330.0, 380.0, 425.0, 445.0, 500.0, 550.0, 590.0):
    Pp = float(tc.psat(T0))
    Ts, L, V = maxwell12(Pp)
    dS = float(V["s"] - L["s"])
    for k in "AB":
        for lab, tabs in (("N=12 ", coarse), ("N_min", final)):
            Ta, dgl, dgv, res = surrogate_sat(tabs, k, Pp, L, V)
            act, pred = Ta - Ts, (dgv - dgl) / dS
            tg = 0.5 * dS * ts.DT_SAT_TARGET
            if lab == "N=12 ":
                ok_pred &= abs(act - pred) < 0.1 * abs(pred) + 2e-7 and res < 1e-9
            else:
                ok_tol &= abs(dgl) <= tg and abs(dgv) <= tg and abs(act) <= ts.DT_SAT_TARGET
                worst = max(worst, abs(act))
            print(f"      {Ts:8.3f}    {k}    {lab}     {dgl:+9.2e}    {dgv:+9.2e}   {tg:6.3f}     {act:+11.3e}      {pred:+11.3e}")
chk.ok(ok_pred, "P7.3: the saturation-temperature shift is predicted to within 10 % by the potential errors alone "
                "(N = 12 tables; derivative errors do not enter at first order)")
chk.ok(ok_tol, f"paired tolerance: at every saturation state of the N_min tables |dg_l|, |dg_v| <= (s_v - s_l) dT_target/2 "
               f"and |dT_sat| <= {ts.DT_SAT_TARGET * 1e3:g} mK at the same state (largest |dT_sat| = {worst * 1e3:.4f} mK)")

print("  Transition bands (liquid in the region-1/region-3 blend, T_sat >= 605 K; vapour in the region-2/region-3")
print("  blend, rho'' >= 100 kg/m3): shift of the saturation temperature against the Maxwell line of regions 1/2")
band_shift = {}
for T0 in (610.0, 616.0, 621.0):
    Pp = float(tc.psat(T0))
    Ts, L, V = maxwell12(Pp)
    row = []
    for k in "AB":
        Ta, _, _, res = surrogate_sat(final, k, Pp, L, V)
        band_shift[T0, k] = Ta - Ts
        row.append(f"({k}) {1e3 * (Ta - Ts):+7.3f} mK")
    print(f"      T_sat = {Ts:.3f} K (rho' = {float(L['rho']):.1f}, rho'' = {float(V['rho']):.1f}):  " + ",  ".join(row)
          + f";  region 4 differs by {1e3 * (T0 - Ts):+.3f} mK")
bs = max(abs(v) for v in band_shift.values())
chk.ok(bs < 0.1, f"in the transition bands the model saturation line follows the blended equations; it leaves the "
                 f"region-1/2 Maxwell line by up to {1e3 * bs:.1f} mK (inter-equation mismatch, not fit error; D7.4)")

print("  Region 3 (both phases above 623.15 K): Maxwell line of the surrogate pair (R3L, R3V) vs that of region 3")
r3_shift = {}
for T0 in (630.0, 640.0, 645.0):
    st = tc.region3(np.linspace(60.0, 760.0, 7001), T0)
    i_v = int(np.argmax(st["dpdrho_T"] < 0))                       # vapour-side spinodal
    i_l = len(st["rho"]) - int(np.argmax(st["dpdrho_T"][::-1] < 0))  # liquid-side spinodal
    p4 = float(tc.psat(T0))
    rv = brentq(lambda r: float(tc.region3(r, T0)["p"]) - p4, 60.0, st["rho"][i_v - 1])
    rl = brentq(lambda r: float(tc.region3(r, T0)["p"]) - p4, st["rho"][i_l], 760.0)
    L, V, res = ts.equilibrium(tc.region3, tc.region3, p4, [np.log(rl), T0 / 1e2, np.log(rv), T0 / 1e2], 1e2)
    row = []
    for k in "AB":
        Ta, dgl, dgv, res2 = surrogate_sat(final, k, p4, L, V)
        r3_shift[T0, k] = Ta - float(L["T"])
        row.append(f"({k}) {1e3 * r3_shift[T0, k]:+.4f} mK (dg_l {dgl:+.1e}, dg_v {dgv:+.1e} J/kg)")
    print(f"      p = {p4 / 1e6:.4f} MPa: region-3 T_sat = {float(L['T']):.4f} K (region 4: {T0:.2f}), "
          f"s_v - s_l = {float(V['s'] - L['s']):.0f} J/(kg K):  " + ",  ".join(row))
w630 = max(abs(r3_shift[T0, k]) for T0 in (630.0, 640.0) for k in "AB")
chk.ok(w630 <= ts.DT_SAT_TARGET, f"region 3, 630 and 640 K: |dT_sat| <= {ts.DT_SAT_TARGET * 1e3:g} mK for both candidates "
                                 f"(largest {1e3 * w630:.4f} mK); 645 K reported only (P7.3 degenerates towards the critical point)")

# ---------------------------------------------------------------------------
# 5. inner Newton of (B): iterations and rejections, no clipping
# ---------------------------------------------------------------------------
print("  (B) inner Newton, tolerance 1e-13, start T0 = T + dT0; iterations mean (max), share of states returned INVALID:")
stats = {}
for name in ("L1b", "V2b", "R3L"):
    ref = sets[name]
    tab = final["B"][0] if name[0] in "LR" and name != "R3V" else final["B"][1]
    row = []
    for d0 in (0.1, 1.0, 5.0, 15.0, 30.0):
        pr = ts.props_B(tab, ref["rho"], ref["e"], ref["T"] + d0)
        good = pr["status"] != ts.INVALID
        stats[name, d0] = (pr["its"][good].mean() if good.any() else np.nan, pr["its"][good].max() if good.any() else 0,
                           1 - good.mean(), np.nanmax(np.abs(pr["T"] - ref["T"])) if good.any() else 0.0,
                           np.nanmax(np.abs(pr["e"] / ref["e"] - 1)) if good.any() else 0.0)
        row.append(f"dT0={d0:g}: {stats[name, d0][0]:.2f} ({stats[name, d0][1]}), {100 * stats[name, d0][2]:.0f} %")
    print(f"      {name}:  " + ";  ".join(row))
chk.ok(all(stats[nm, d0][2] == 0 and stats[nm, d0][1] <= 5 for nm in ("L1b", "V2b", "R3L") for d0 in (0.1, 1.0, 5.0)),
       "(B): from start errors up to 5 K every state converges in at most 5 iterations, none is rejected")
chk.ok(all(s[3] < 1e-3 and s[4] < 1e-11 for s in stats.values()),
       "(B): every state that is not flagged INVALID is a converged solution of e(rho, T) = e "
       "(|e/e_in - 1| < 1e-11, |dT| < 1 mK); no clipped temperature is ever returned")
chk.finish()
