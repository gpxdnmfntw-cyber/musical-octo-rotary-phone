"""T3 check: the prototype tables cover the domains the chapter claims (D2.5).

Every state of the claimed admissible domains must be IN_TABLE for both
candidates (no silent extension), on tables of the degrees t3_surrogate.DEGREES:

  liquid:  region 1, 273.16 <= T <= 623.15 K, p_lo(T) <= p <= 25 MPa;
           region 3, 623.15 <= T <= 650 K, rho >= rho_c, kappa_T > 0, p_lo(T) <= p <= 25 MPa
  vapour:  region 2 (eq. 15), 0.004 <= rho <= 100 kg/m3, T_low(rho) <= T <= 700 K,
           T_low = subcooling limit (10 K tanh((T_c - T_sat)/40 K));
           region 3, 623.15 <= T <= 650 K, 125 <= rho <= rho_c, kappa_T > 0;
           transition band 100 < rho < 125 kg/m3, 623.15 <= T <= 650 K
Also: the source equations are stable on the claimed domains, and the pressure
range 16.53 .. 21 MPa (and up to 25 MPa) is covered for 623.15 .. 650 K.
"""
import numpy as np

import t3_common as tc
import t3_surrogate as ts

chk = tc.Check("t3_domain")
rng = np.random.default_rng(11)
tabs = {k: ts.build(k, ts.DEGREES[k]) for k in "AB"}
n = 6000


def edges(m):
    fr, uu = rng.uniform(0, 1, m), rng.uniform(0, 1, m)
    k = m // 10
    fr[:k], fr[k:2 * k], uu[2 * k:3 * k], uu[3 * k:4 * k] = 0.0, 1.0, 0.0, 1.0
    fr[4 * k:4 * k + 4], uu[4 * k:4 * k + 4] = (0, 0, 1, 1), (0, 1, 0, 1)
    return fr, uu


def status(k, phase, st):
    return ts.evaluate(tabs[k][phase], st["rho"], st["e"], st["T"] + 1.0)


# liquid, region 1
fr, uu = edges(n)
T = 273.16 + uu * (ts.T_TOP1 - 273.16)
L1 = tc.region1(ts.p_lo_liquid(T) + fr * (ts.P_HI - ts.p_lo_liquid(T)), T)
chk.ok(np.all(L1["cv"] > 0) and np.all(L1["kT"] > 0) and np.all(L1["c2"] > 0),
       f"region 1 is stable (c_v, kappa_T, c^2 > 0) on the claimed liquid domain; lowest pressure {L1['p'].min() / 1e6:.2f} MPa, "
       f"superheat window p_sat - p_lo = {(tc.psat(300.0) - ts.p_lo_liquid(300.0)) / 1e6:.2f} MPa at 300 K, "
       f"{(tc.psat(600.0) - ts.p_lo_liquid(600.0)) / 1e6:.2f} MPa at 600 K, "
       f"{(tc.psat(623.15) - ts.p_lo_liquid(623.15)) / 1e6:.2f} MPa at 623.15 K")
for k in "AB":
    pr = status(k, "liq", L1)
    chk.ok(np.all(pr["status"] == ts.IN_TABLE),
           f"({k}) liquid, region 1, 273.16..623.15 K, p_lo(T)..25 MPa: all {n} states (interior, edges, corners) in_table")

# vapour, region 2
fr, uu = edges(n)
rho = np.exp(np.log(ts.RHO_V_LO) + uu * np.log(ts.RHO_BL[0] * (1 - 1e-12) / ts.RHO_V_LO))   # rho <= 100: T up to 700 K
Tl = ts.vapour_T_low(rho)
V2 = ts.reference("2", "B", rho, Tl + fr * (ts.T_V_HI - Tl))
lowT = ts.reference("2", "B", rho, Tl)
T4 = np.array([np.interp(p, tc.psat(np.linspace(255.0, 647.0, 4000)), np.linspace(255.0, 647.0, 4000)) for p in lowT["p"]])
sub = T4 - Tl
chk.ok(np.all(V2["cv"] > 0) and np.all(V2["kT"] > 0) and np.all(V2["c2"] > 0),
       "eq. 15 is stable on the claimed vapour domain (c_v, kappa_T, c^2 > 0), including its subcooled edge")
m500 = T4 < 500.0
chk.ok(np.min(sub[m500]) > 9.95 and np.min(sub) > 7.0,
       f"subcooling covered at the lower edge: {np.min(sub[m500]):.2f}..{np.max(sub):.2f} K for T_sat < 500 K, "
       f"{np.min(sub[T4 < 550.0]):.2f} K at 550 K, {np.min(sub[T4 < 600.0]):.2f} K at 600 K, "
       f"narrowing to {np.min(sub):.2f} K at rho = 100 kg/m3 (T_sat = {T4[np.argmin(sub)]:.1f} K)")
for k in "AB":
    pr = status(k, "vap", V2)
    chk.ok(np.all(pr["status"] == ts.IN_TABLE),
           f"({k}) vapour, eq. 15, {ts.RHO_V_LO}..{ts.RHO_BL[0]:.0f} kg/m3, T_low(rho)..700 K: all {n} states in_table "
           f"(T {V2['T'].min():.1f}..700 K, p {V2['p'].min():.0f} Pa..{V2['p'].max() / 1e6:.1f} MPa)")

# region 3, 623.15..650 K
fr, uu = edges(4 * n)
R3 = tc.region3(ts.RHO_BL[1] + uu * (ts.RHO3_L[1] - ts.RHO_BL[1]), ts.T_TOP1 + fr * (650.0 - ts.T_TOP1))
m = np.where(R3["rho"] >= tc.RHOC, ts.liquid_claim_r3(R3), R3["dpdrho_T"] > 0)
R3 = {q: v[m] for q, v in R3.items()}
near = (np.abs(R3["T"] - tc.TC) < 3.0) & (np.abs(R3["rho"] - tc.RHOC) < 80.0)
chk.ok(np.all(R3["c2"] > 0) and np.all(R3["cv"] > 0),
       f"region 3 has c^2 > 0, c_v > 0 on its {m.sum()} sampled stable and metastable states "
       f"(p {R3['p'].min() / 1e6:.2f}..{R3['p'].max() / 1e6:.2f} MPa; min c = {np.sqrt(R3['c2'].min()):.0f} m/s; "
       f"c_v up to {R3['cv'].max():.0f} J/(kg K) in the near-critical band)")
for k in "AB":
    okc, worst = True, 0.0
    for phase, mm in (("vap", R3["rho"] <= tc.RHOC), ("liq", R3["rho"] >= tc.RHOC)):
        st = {q: v[mm] for q, v in R3.items()}
        pr = status(k, phase, st)
        okc &= bool(np.all(pr["status"] == ts.IN_TABLE))
        worst = max(worst, float(np.nanmax(np.abs(pr["p"] / st["p"] - 1))))
    st = {q: v[near] for q, v in R3.items()}
    e_nc = {ph: ts.errors(status(k, ph, {q: v[mk] for q, v in st.items()}), {q: v[mk] for q, v in st.items()}, "3")
            for ph, mk in (("vap", st["rho"] <= tc.RHOC), ("liq", st["rho"] >= tc.RHOC))}
    nc = {q: max(e_nc[ph][q] for ph in e_nc) for q in ("T", "p", "c2", "cv", "d3")}
    chk.ok(okc and all(nc[q] <= ts.TOL[q] for q in nc),
           f"({k}) region 3, 623.15..650 K, p <= 25 MPa: all states in_table on the phase table of their side of rho_c; "
           f"near-critical band |T - T_c| < 3 K, |rho - rho_c| < 80 kg/m3 ({near.sum()} states) within the tolerance table: "
           f"|dT| {nc['T']:.1e} K, |dp|/(rho c2) {nc['p']:.1e}, |dc2|/c2 {nc['c2']:.1e}, |dcv|/cv {nc['cv']:.1e}, grad c2 {nc['d3']:.1e}")

# pressure coverage 623.15..650 K: every p up to 25 MPa has an in_table state on each isotherm
okp, pmin_gap = True, 0.0
for T0 in np.linspace(ts.T_TOP1, 650.0, 28):
    rr = np.linspace(ts.RHO_BL[1], ts.RHO3_L[1], 4000)
    st = tc.region3(rr, T0)
    stab = st["dpdrho_T"] > 0
    pv = tc.region3(ts.RHO_BL[1], T0)["p"]                         # below: region 2 / transition band
    if T0 >= tc.TC:
        okp &= bool(stab.all() and st["p"][-1] >= ts.P_HI)       # one branch, monotone, from pv to > 25 MPa
    else:
        i_v = int(np.argmax(~stab))
        i_l = len(rr) - int(np.argmax(~stab[::-1]))
        okp &= bool(st["p"][i_l] < st["p"][i_v - 1] and st["p"][-1] >= ts.P_HI)   # branches overlap in p
    v2 = ts.reference("2", "B", np.array([ts.RHO_BL[0]]), np.array([T0]))
    okp &= bool(v2["p"][0] < pv < 21e6)
chk.ok(okp, "pressure coverage for 623.15 <= T <= 650 K: the vapour-side and liquid-side branches of the tables overlap "
            "in pressure (or are one monotone branch above T_c) and reach 25 MPa; with eq. 15 below 100 kg/m3 every "
            "pressure up to 25 MPa (requirement: at least 21 MPa) has an in_table state")

# transition band of the vapour table: in_table as well
rho = rng.uniform(ts.RHO_BL[0], ts.RHO_BL[1], 2000)
Tq = rng.uniform(ts.T_TOP1, 650.0, 2000)
st = ts.reference("2", "B", rho, Tq)
for k in "AB":
    pr = status(k, "vap", st)
    chk.ok(np.all(pr["status"] == ts.IN_TABLE), f"({k}) vapour transition band 100..125 kg/m3, 623.15..650 K: all states in_table")
chk.finish()
