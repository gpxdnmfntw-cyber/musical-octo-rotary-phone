"""T9 check: what the M2 targets of the steam generator need from the closures (T9 section 7).

Zero-dimensional estimates with the DCD values of app/apr1400/validation/steady-state.md (IDs F1..F13) and
IAPWS-IF97.  This is not the APR1400 model; it sizes sensitivities.

 (1) Steam flow: energy and mass balance of the steam generator reproduces F5 from F1, F4, F6, F13 and shows
     that no T9 closure enters; sensitivities to exit steam superheat, moisture and dome pressure.
 (2) Cold leg temperature: effectiveness relation of a single-stream sink; dT_cold / dlnU.
 (3) Thermal resistance budget of the evaporator: primary film, tube wall, boiling side; implied residual
     (fouling) resistance against the DCD evaporator coefficient F12 for each boiling law.
 (4) Inventory: change of the bundle fluid mass with the drag law (from t9_channel) in terms of F7.
Assumptions that are not DCD values are marked ASSUMED.
"""
import math

from t9_common import Check, Sat, liq, vap, transport, NB_LAWS, nu_dittus_boelter, nu_gnielinski, h_conv, h_chen
import t9_channel as ch

F1 = 2001.7e6           # W, heat transfer rate per SG
F4 = 6.895e6            # Pa, steam dome pressure
F5 = 1130.8             # kg/s, steam flow per SG
F6 = 505.37             # K, feedwater temperature
F7 = 98895.0            # kg, secondary inventory per SG
F12_EVAP = 7541.0       # W/m2/K, overall coefficient, evaporator
MOIST, BLOWDOWN = 0.0025, 0.002
N_TUBES, L_TUBE, AREA = 13102, 19.391, 15205.0
D_O, WALL = 0.01905, 0.0010668
T_HOT, T_COLD, M_PRIM, P_PRIM = 597.04, 563.71, 10496.0, 15.444e6
K_WALL = 17.3           # W/m/K ASSUMED: Alloy 690 at 300 C (manufacturer's bulletin; owned by WP-DATA)


def steam_flow(duty, p, T_fw, moist, blow, superheat=0.0):
    s = Sat(p)
    hg = float(vap(p, s.T + superheat)["h"])
    h_out = (1 - moist) * hg + moist * s.hl
    h_fw = float(liq(p, T_fw)["h"])
    return duty / (h_out - h_fw + blow * (s.hl - h_fw))


def main():
    c = Check("t9_sg_budget")
    s = Sat(F4)

    # ---- (1) steam flow ---------------------------------------------------------------------------
    ms = steam_flow(F1, F4, F6, MOIST, BLOWDOWN)
    c.ok(abs(ms / F5 - 1) < 0.002, "steam flow from the energy balance: %.1f kg/s against F5 = %.1f kg/s (%+.2f %%)" % (ms, F5, 100 * (ms / F5 - 1)))
    d_sh = steam_flow(F1, F4, F6, MOIST, BLOWDOWN, 1.0) / ms - 1
    d_mo = steam_flow(F1, F4, F6, 2 * MOIST, BLOWDOWN) / ms - 1
    d_p = steam_flow(F1, F4 + 1e5, F6, MOIST, BLOWDOWN) / ms - 1
    print("    sensitivities of the steam flow: exit steam superheat %+.3f %%/K, moisture 0.25 %% -> 0.5 %%: %+.3f %%, dome pressure %+.4f %%/bar"
          % (100 * d_sh, 100 * d_mo, 100 * d_p))
    c.ok(abs(d_sh) < 0.004 and abs(d_mo) < 0.004, "1 %% of steam flow corresponds to %.1f K of exit steam superheat" % (0.01 / abs(d_sh)))

    # ---- (2) cold leg temperature -----------------------------------------------------------------
    ntu = math.log((T_HOT - s.T) / (T_COLD - s.T))
    dT = (T_COLD - s.T) * ntu
    tol_U = 0.3333 / dT
    c.ok(0.02 < tol_U < 0.04,
         "single-stream sink at Ts = %.2f K: NTU = %.3f, dT_cold = %.2f K per unit dlnU; the 0.33 K tolerance is %.1f %% of U"
         % (s.T, ntu, dT, 100 * tol_U))
    lmtd = (T_HOT - T_COLD) / ntu
    print("    log-mean temperature difference %.2f K, mean flux F1/area %.1f kW/m2, implied mean U %.2f kW/m2/K"
          % (lmtd, F1 / AREA / 1e3, F1 / AREA / lmtd / 1e3))

    # ---- (3) resistance budget ----------------------------------------------------------------------
    d_i = D_O - 2 * WALL
    Tm = 0.5 * (T_HOT + T_COLD)
    Lp = liq(P_PRIM, Tm)
    mu_p, k_p = transport(float(Lp["rho"]), Tm, Lp)
    pr_p = mu_p * float(Lp["cp"]) / k_p
    G_p = M_PRIM / (N_TUBES * math.pi * d_i ** 2 / 4)
    Re_p = G_p * d_i / mu_p
    h_p = nu_dittus_boelter(Re_p, pr_p, 0.3) * k_p / d_i
    R_p = D_O / (d_i * h_p)
    R_w = 0.5 * D_O * math.log(D_O / d_i) / K_WALL
    q = F1 / AREA
    print("    primary side: G = %.0f kg/m2/s, Re = %.3e, Pr = %.4f, h = %.2f kW/m2/K (Dittus-Boelter, cooling)" % (G_p, Re_p, pr_p, h_p / 1e3))
    # secondary convective coefficient at a representative bundle state (t9_channel: u1 about 1.6 m/s at mid height)
    hc = h_conv(s.rl, 1.6, s.mul, s.kl, s.prl, ch.DH)
    R_tot = 1.0 / F12_EVAP
    print("    resistances referred to the outer surface [1e-6 m2 K/W]: primary film %.2f, tube wall %.2f, DCD total (1/F12) %.2f"
          % (1e6 * R_p, 1e6 * R_w, 1e6 * R_tot))
    res = {}
    for law in NB_LAWS:
        B, m = NB_LAWS[law](F4)
        lo, hi = 1e-3, 50.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if B * mid ** m + hc * mid < q else (lo, mid)
        R_s = lo / q
        res[law] = (R_s, R_tot - R_p - R_w - R_s)
        print("    %-12s boiling side %.2f (wall superheat %.3f K), residual for fouling %+.2f, U without fouling %.3f kW/m2/K"
              % (law, 1e6 * R_s, lo, 1e6 * res[law][1], 1e-3 / (R_p + R_w + R_s)))
    # D36 sensitivity rows (ADR 0036 E4), from unrounded terms (ADR 0075): Gnielinski tube-side film (U31),
    # and in addition the tube conductivity 5 % lower (U30)
    h_pg = nu_gnielinski(Re_p, pr_p) * k_p / d_i
    R_pg = D_O / (d_i * h_pg)
    R_w5 = R_w / 0.95
    print("    D36 rows: Gnielinski primary film h = %.2f kW/m2/K (%.2f %% below Dittus-Boelter, %+.3f on the primary resistance);"
          " conductivity 5 %% lower: %+.3f on the wall resistance" % (h_pg / 1e3, 100 * (1 - h_pg / h_p), 1e6 * (R_pg - R_p), 1e6 * (R_w5 - R_w)))
    d36 = {}
    for law in NB_LAWS:
        R_s = res[law][0]
        d36[law] = (res[law][1], R_tot - R_pg - R_w - R_s, R_tot - R_pg - R_w5 - R_s)
        print("    %-12s residual for fouling: budget %+.2f, Gnielinski film %+.2f, and conductivity 5 %% lower %+.2f"
              % (law, *(1e6 * v for v in d36[law])))
    c.ok(min(d36["gorenflo"]) > 0.0 and d36["jens-lottes"][1] < 0.0 and d36["jens-lottes"][2] < 0.0,
         "D36: Gorenflo positive in the three cases (%+.2f, %+.2f, %+.2f); Jens-Lottes negative in the two sensitivity cases (%+.2f, %+.2f)"
         % (*(1e6 * v for v in d36["gorenflo"]), 1e6 * d36["jens-lottes"][1], 1e6 * d36["jens-lottes"][2]))
    hch = h_chen(q, s, 630.0, 0.15, ch.DH)[0]
    res_chen = R_tot - R_p - R_w - 1.0 / hch
    print("    %-12s boiling side %.2f, residual for fouling %+.2f (G = 630 kg/m2/s, x = 0.15, with suppression factor)"
          % ("chen", 1e6 / hch, 1e6 * res_chen))
    c.ok(res_chen < 0.0 < res["gorenflo"][1],
         "residual for fouling: %+.2f with Chen (inadmissible), %+.2f with the baseline, in 1e-6 m2 K/W"
         % (1e6 * res_chen, 1e6 * res["gorenflo"][1]))
    share_w = R_w / R_tot
    c.ok(share_w > 0.4, "the tube wall is %.0f %% of the DCD evaporator resistance; the boiling side is %.0f %% (Gorenflo)"
         % (100 * share_w, 100 * res["gorenflo"][0] / R_tot))
    spread = (res["jens-lottes"][0] - res["gorenflo"][0]) / R_tot
    c.ok(spread > tol_U, "Jens-Lottes instead of Gorenflo changes U by %.1f %%, more than the %.1f %% that 0.33 K allows"
         % (100 * spread, 100 * tol_U))
    c.ok(abs(res["thom"][0] - res["gorenflo"][0]) / R_tot < tol_U,
         "Thom instead of Gorenflo changes U by %.1f %%, less than that" % (100 * abs(res["thom"][0] - res["gorenflo"][0]) / R_tot))
    dk = R_w * 0.05 / R_tot
    c.ok(dk > 0.02, "5 %% uncertainty of the wall conductivity changes U by %.1f %%" % (100 * dk))
    margin = res["gorenflo"][1] / R_tot
    c.ok(abs(margin) < 0.15, "the residual left for fouling is within 15 %% of the total resistance (%.1f %%)" % (100 * margin))

    # ---- (4) inventory --------------------------------------------------------------------------------
    cell = 2 * ch.A_SUB                                   # flow area per tube, ASSUMED pitch
    v_bundle = N_TUBES * L_TUBE * cell
    ref = ch.run(ch.Case())
    lo_, hi_ = ch.run(ch.Case(drag=0.5)), ch.run(ch.Case(drag=2.0))
    m_b = ref["mass"] / ch.LEN * v_bundle
    dm = [(r["mass"] / ref["mass"] - 1) * m_b for r in (lo_, hi_)]
    print("    bundle fluid volume %.1f m3 (ASSUMED pitch 25.4 mm), bundle fluid mass %.0f kg = %.0f %% of F7"
          % (v_bundle, m_b, 100 * m_b / F7))
    print("    drag x 0.5: %+.0f kg (%+.2f %% of F7); drag x 2: %+.0f kg (%+.2f %% of F7); equivalent downcomer water volume %.2f, %.2f m3"
          % (dm[0], 100 * dm[0] / F7, dm[1], 100 * dm[1] / F7, dm[0] / s.rl, dm[1] / s.rl))
    c.ok(0.005 < max(abs(v) for v in dm) / F7 < 0.03,
         "a factor 2 in the drag law moves the inventory by up to %.1f %% of F7, at the 1 %% scale of the metric"
         % (100 * max(abs(v) for v in dm) / F7))
    c.finish()


if __name__ == "__main__":
    main()
