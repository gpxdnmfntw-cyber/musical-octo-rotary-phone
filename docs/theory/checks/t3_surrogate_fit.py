"""T3 check: prototype surrogates (A) s(rho,e) and (B) f(rho,T) fitted to IF97.

One liquid patch (region 1, 300-600 K, p_sat - 4 MPa .. 25 MPa) and one vapour
patch (region 2 eq. 15, 0.5-50 kg/m3, 5 % supersaturation .. 700 K); see
t3_surrogate.py.  Measures

 1. convergence of T, p, c^2, c_v, g with the degree N for (A) and (B)
    (potential -> first -> second derivatives, section 6);
 2. that the analytic c^2 of the surrogate equals the finite-difference
    isentropic dp/drho of the *same surrogate* even for a coarse fit
    (thermodynamic consistency is structural, P3.4);
 3. the shift of the surrogate saturation temperature (Gibbs-relaxation
    equilibrium) and its first-order prediction from the potential error
    alone (P7.3);
 4. inner-Newton iteration counts for (B) and the necessity of the C^2
    extension outside the patch (D10.1).
This is a preliminary data point for the (A) vs (B) benchmark, not the benchmark.
"""
import numpy as np
from scipy.optimize import brentq, root

import t3_common as tc
import t3_surrogate as ts

chk = tc.Check("t3_surrogate_fit")
rng = np.random.default_rng(3)
xt, yt = rng.uniform(-1, 1, 2000), rng.uniform(-1, 1, 2000)
NS = (4, 8, 12, 16, 20, 24)

patches = {}
refs = {}
err = {}
print("  max errors over 2000 random states of the patch")
for phase in ("liq", "vap"):
    for kind in ("A", "B"):
        P = ts.make_patch(phase, kind)
        q, z = P.to_phys(xt, yt)
        ref = ts.reference(phase, kind, q, z)
        refs[phase, kind] = ref
        print(f"  {phase} ({kind}):  T {ref['T'].min():.0f}..{ref['T'].max():.0f} K,  "
              f"p {ref['p'].min() / 1e6:.2f}..{ref['p'].max() / 1e6:.2f} MPa,  "
              f"rho {ref['rho'].min():.2f}..{ref['rho'].max():.1f} kg/m3")
        print("      N   |d pot|    |dT| [K]   |dp| [Pa]   |dp|/(rho c2)  |dc2|/c2   |dcv|/cv   |dg| [J/kg]"
              + ("   inner its (dT0=5 K)" if kind == "B" else ""))
        for n in NS:
            P.fit(n, ts.potential(phase, kind, P))
            if kind == "A":
                pr = P.props_A(ref["rho"], ref["e"])
                pot_ref, pot_scale = ref["s"], 1.0
            else:
                pr = P.props_B(ref["rho"], ref["e"], ref["T"] + 5.0)
                pot_ref, pot_scale = ref["f"], ref["T"]      # delta f / T ~ entropy units
            e_ = dict(pot=np.max(np.abs(pr["pot"] - pot_ref) / pot_scale),
                      T=np.max(np.abs(pr["T"] - ref["T"])),
                      p=np.max(np.abs(pr["p"] - ref["p"])),
                      pr=np.max(np.abs(pr["p"] - ref["p"]) / (ref["rho"] * ref["c2"])),
                      c2=np.max(np.abs(pr["c2"] / ref["c2"] - 1)),
                      cv=np.max(np.abs(pr["cv"] / ref["cv"] - 1)),
                      g=np.max(np.abs(pr["g"] - ref["g"])))
            err[phase, kind, n] = e_
            its = f"   {pr['its'].mean():.2f} (max {pr['its'].max()})" if kind == "B" else ""
            print(f"     {n:3d}  {e_['pot']:9.2e}  {e_['T']:9.2e}  {e_['p']:9.2e}   {e_['pr']:9.2e}    "
                  f"{e_['c2']:9.2e}  {e_['cv']:9.2e}  {e_['g']:9.2e}{its}")
            patches[phase, kind, n] = (P.c.copy(), P)

for phase in ("liq", "vap"):
    for kind in ("A", "B"):
        e8, e24 = err[phase, kind, 8], err[phase, kind, 24]
        chk.ok(all(e24[k] < 2e-3 * e8[k] for k in ("pot", "T", "p", "g"))
               and e24["c2"] < 1e-2 * e8["c2"],
               f"{phase} ({kind}): spectral convergence, N = 8 -> 24 reduces potential/first-derivative "
               f"errors by > 500 and the c^2 error by > 100")
        e20 = err[phase, kind, 20]
        chk.ok(e20["T"] < 2e-4 and e20["pr"] < 1e-6 and e20["c2"] < 2e-4 and e20["g"] < 0.5,
               f"{phase} ({kind}): N = 20 meets |dT| < 0.2 mK, |dp| < 1e-6 rho c^2, |dc2|/c2 < 2e-4, "
               f"|dg| < 0.5 J/kg  (got {e20['T']:.1e} K, {e20['pr']:.1e}, {e20['c2']:.1e}, {e20['g']:.1e})")
    r = [err[phase, "B", n]["p"] / err[phase, "A", n]["p"] for n in (12, 16, 20)]
    print(f"  {phase}: pressure error ratio (B)/(A) at N = 12, 16, 20: " + ", ".join(f"{x:.1f}" for x in r))
amp = [err[ph, k, n]["c2"] / err[ph, k, n]["pr"] for ph in ("liq", "vap") for k in ("A", "B") for n in (12, 16, 20)]
chk.ok(min(amp) > 3.0,
       f"second-derivative quantity c^2 is less accurate than first-derivative quantity p at equal N "
       f"(relative error ratio between {min(amp):.0f} and {max(amp):.0f})")


def use(phase, kind, n):
    c, P = patches[phase, kind, n]
    P.c = c
    return P


# ---------------------------------------------------------------------------
# 2. structural consistency on a deliberately coarse fit (N = 6 would do; use 8)
# ---------------------------------------------------------------------------
P = use("vap", "A", 8)
ref = refs["vap", "A"]
rho0, e0 = ref["rho"][:200], ref["e"][:200]
pr0 = P.props_A(rho0, e0)
h = 1e-4 * rho0
# one centred RK-free step along the surrogate isentrope de = p/rho^2 drho (midpoint rule)
ep = e0 + pr0["p"] / rho0 ** 2 * h
em = e0 - pr0["p"] / rho0 ** 2 * h
c2_fd = (P.props_A(rho0 + h, ep)["p"] - P.props_A(rho0 - h, em)["p"]) / (2 * h)
d_struct = np.max(np.abs(c2_fd / pr0["c2"] - 1))
d_fit = err["vap", "A", 8]["c2"]
chk.ok(d_struct < 1e-6 and d_fit > 1e-3,
       f"(A), N = 8: analytic c^2 equals FD isentropic dp/drho of the same surrogate to {d_struct:.1e} "
       f"although the fit error of c^2 is {d_fit:.1e} (consistency is structural, accuracy is not)")
g0 = pr0["g"]
dg = P.props_A(rho0 + h, e0)["g"] - P.props_A(rho0 - h, e0)["g"]
dp_ = P.props_A(rho0 + h, e0)["p"] - P.props_A(rho0 - h, e0)["p"]
dT_ = P.props_A(rho0 + h, e0)["T"] - P.props_A(rho0 - h, e0)["T"]
gd = np.max(np.abs(dg - (dp_ / rho0 - pr0["s"] * dT_)) / np.abs(dp_ / rho0))
chk.ok(gd < 1e-6, f"(A), N = 8: Gibbs-Duhem dg = v dp - s dT holds along rho-lines to {gd:.1e} (FD)")

# ---------------------------------------------------------------------------
# 3. saturation line of the surrogate pair
# ---------------------------------------------------------------------------
print("  Surrogate saturation temperature (p_l = p_v = P, T_l = T_v, g_l = g_v) vs Maxwell line of the")
print("  fitted equations; prediction dT = (dg_v - dg_l)/(s_v - s_l), dg = -T ds (A) or df (B):")
print("      P [MPa]  kind   N    dT_sat actual [K]   predicted [K]")
ok_pred = True
worst20 = 0.0
for PM in (0.5, 2.0, 6.0):
    Pp = PM * 1e6
    T4 = brentq(lambda T: float(tc.psat(T)) - Pp, 300.0, 600.0)
    Ts = brentq(lambda T: float(tc.region1(Pp, T)["g"] - tc.region2(Pp, T)["g"]), T4 - 1.0, T4 + 1.0,
                xtol=1e-12)
    L, V = tc.region1(Pp, Ts), tc.region2(Pp, Ts)
    for kind in ("A", "B"):
        for n in (8, 12, 20):
            PL, PV = use("liq", kind, n), use("vap", kind, n)
            cL, cV = PL.c.copy(), PV.c.copy()

            def props(Pt, c, rho, z):
                Pt.c = c
                return Pt.props_A(rho, z) if kind == "A" else Pt.props_B_rhoT(rho, z)

            zL = float(L["e"]) if kind == "A" else Ts
            zV = float(V["e"]) if kind == "A" else Ts
            zs = 1e6 if kind == "A" else 1e2

            def F(x):
                a = props(PL, cL, np.exp(x[0]), x[1] * zs)
                b = props(PV, cV, np.exp(x[2]), x[3] * zs)
                return [float(a["p"]) / Pp - 1, float(b["p"]) / Pp - 1,
                        float(a["T"] - b["T"]) / Ts, float(a["g"] - b["g"]) / 1e5]

            sol = root(F, [np.log(float(L["rho"])), zL / zs, np.log(float(V["rho"])), zV / zs],
                       method="hybr", tol=1e-14)
            Tact = float(props(PL, cL, np.exp(sol.x[0]), sol.x[1] * zs)["T"])
            a = props(PL, cL, float(L["rho"]), zL)
            b = props(PV, cV, float(V["rho"]), zV)
            if kind == "A":
                dgl, dgv = -Ts * float(a["pot"] - L["s"]), -Ts * float(b["pot"] - V["s"])
            else:
                dgl, dgv = float(a["pot"] - L["f"]), float(b["pot"] - V["f"])
            pred = (dgv - dgl) / float(V["s"] - L["s"])
            act = Tact - Ts
            if n < 20:
                ok_pred &= abs(act - pred) < 0.1 * abs(pred) + 2e-7
            else:
                worst20 = max(worst20, abs(act))
            print(f"      {PM:5.1f}    {kind}    {n:2d}     {act:+12.3e}     {pred:+12.3e}")
chk.ok(ok_pred, "P7.3: the saturation-temperature shift is predicted to within 10 % by the potential "
                "errors alone (derivative errors do not enter at first order)")
chk.ok(worst20 < 5e-5, f"N = 20: surrogate saturation temperature within {1e3 * worst20:.3f} mK of the Maxwell "
                       "line of the fitted equations (IF97's own region-1/2/4 defect is ~3.5 mK)")

# ---------------------------------------------------------------------------
# 4. inner Newton of (B) and the extension outside the patch
# ---------------------------------------------------------------------------
print("  (B) inner Newton, tolerance 1e-13, iterations mean (max):")
okn = True
for phase in ("liq", "vap"):
    P = use(phase, "B", 20)
    ref = refs[phase, "B"]
    row = []
    for d0 in (0.1, 1.0, 5.0, 30.0):
        pr = P.props_B(ref["rho"], ref["e"], ref["T"] + d0)
        okn &= np.max(np.abs(pr["T"] - ref["T"])) < 1e-3
        row.append(f"dT0={d0:g} K: {pr['its'].mean():.2f} ({pr['its'].max()})")
    print(f"      {phase}:  " + ";  ".join(row))
chk.ok(okn, "(B): inner Newton converges from start errors of 0.1 .. 30 K on both patches "
            "(liquid iterates leave the thin band and rely on the C^2 extension)")

# without the extension: raw polynomial evaluated outside [-1,1]
ref = refs["liq", "B"]
print("  liquid band (B), states displaced by dT0 at fixed rho (the inner Newton start): error of f [J/kg]")
print("      N   dT0 [K]   outside band   max |x|    raw polynomial    C^2 extension")
worst_ratio = 0.0
tab = {}
for n in (16, 24):
    P = use("liq", "B", n)
    for d0 in (5.0, 15.0, 30.0):
        Tq = ref["T"] + d0
        m = Tq < 598.0
        qq = np.log(ref["rho"][m])
        x, y = P.to_ref(qq, Tq[m])
        exact = ts.reference("liq", "B", qq, Tq[m])["f"]
        raw = np.max(np.abs(tc.val2(P.c, x, y) - exact))
        ext = np.max(np.abs(P.jet(qq, Tq[m])[0] - exact))
        tab[n, d0] = (raw, ext)
        print(f"     {n:3d}   {d0:5.1f}      {100 * np.mean(np.abs(x) > 1):3.0f} %       {np.max(np.abs(x)):6.2f}"
              f"     {raw:10.3e}      {ext:10.3e}")
chk.ok(tab[24, 30.0][0] > 1e3 * tab[24, 30.0][1] and tab[24, 30.0][0] > 1e6 * tab[24, 5.0][0],
       "D10.1: the raw polynomial is harmless just outside the patch but explodes with the excursion "
       f"({tab[24, 5.0][0]:.1e} -> {tab[24, 30.0][0]:.1e} J/kg at N = 24), the clamped Taylor extension "
       f"stays bounded ({tab[24, 30.0][1]:.1e} J/kg)")
P = use("liq", "B", 24)
# C^2 continuity of the extension across the patch edge
q0, z0 = P.to_phys(np.array([1.0]), np.array([0.3]))
wq = np.polynomial.chebyshev.chebval(0.3, P.w)
jm = P.jet(q0 - 1e-9 * wq, z0)
jp = P.jet(q0 + 1e-9 * wq, z0)
jump = max(abs(float(b[0] - a[0])) / (abs(float(a[0])) + 1e-300) for a, b in zip(jm, jp))
chk.ok(jump < 1e-5, f"D10.1: value, gradient and Hessian are continuous across the patch edge "
                    f"(relative jumps < {jump:.1e} over a step of 2e-9 patch widths)")
chk.finish()
