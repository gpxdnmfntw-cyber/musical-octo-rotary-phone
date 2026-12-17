"""Reference values for tests/closures from the T9 reference implementation (t9_common.py).

WP-CLOS (issue #92).  T9 (PR #120) ships docs/theory/checks/t9_common.py, the Python reference of
every closure, and t9_all.py, which runs its checks.  This script evaluates the same reference
functions at fixed inputs and prints C++ initialisers that tests/closures/test_closures_reference.cpp
pastes verbatim, so that the C++ kernels are compared with the reference formula by formula,
with identical inputs (no property evaluation in between).  It also prints the T9 numbers
the tests re-derive in C++ from IF97 and stdg::eos::transport (boiling coefficients, onset
superheats, the SG resistance budget), at full precision, for the record.  Since ADR 0075 the
conductivity of t9_common includes lambda_2 and its wall friction uses churchill_colebrook.

Usage:  python3 tools/closures/t9_reference.py [--checks DIR]
DIR defaults to docs/theory/checks (the T9 check directory once #120 is merged).  The values in
the test were generated from #120 at e1a0bac.  Needs numpy, scipy and the PyPI package iapws.
"""
import argparse
import math
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--checks", default=os.path.join(here, "..", "..", "docs", "theory", "checks"))
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.checks))
    import t9_common as c  # noqa: E402

    def out(name, v):
        print("    {%-28s %.17g}," % ('"%s",' % name, v))

    print("// formula-level reference values (t9_common.py), inputs fixed below")
    print("  // boiling laws: (B, m) at p")
    for p in (1.0e6, 6.895e6, 15.0e6):
        for law in ("gorenflo", "thom", "jens-lottes"):
            B, m = c.NB_LAWS[law](p)
            out("B %s %.4g" % (law, p), B)
            out("m %s %.4g" % (law, p), m)

    # one wall-heat state (Def. 3.3): inputs
    Tw, T1, T2, Ts = 561.3, 557.2, 558.4, 557.96
    hc1, hc2, a1, Dh = 2.1e4, 3.4e3, 0.35, 0.0183
    w = c.wall_weights(a1, Dh)
    B, m = c.nb_gorenflo(6.895e6)
    sig, k1, hfg, rho2 = 0.0179, 0.57, 1.5e6, 36.0
    delta = c.onset_superheat(hc1, Ts, sig, k1, hfg, rho2)
    q1, q2, qe = c.wall_heat(Tw, T1, T2, Ts, hc1, hc2, w, B, m, delta)
    print("  // wall heat at Tw=%r T1=%r T2=%r Ts=%r hc1=%r hc2=%r a1=%r Dh=%r sig=%r k1=%r hfg=%r rho2=%r"
          % (Tw, T1, T2, Ts, hc1, hc2, a1, Dh, sig, k1, hfg, rho2))
    out("w1", w[0]); out("w2", w[1]); out("delta", delta)
    out("q1", q1); out("q2", q2); out("qe", qe)

    # friction (churchill_colebrook, the D33 default, in t9_common since ADR 0075), drag, conductances
    rho, u, mu = (740.0, 36.0), (1.6, 2.3), (9.1e-5, 1.9e-5)
    tau = c.wall_friction(0.4, rho, u, mu, Dh, phi=1.3)
    print("  // friction (churchill_colebrook) a1=0.4 rho=%r u=%r mu=%r Dh=%r phi=1.3" % (rho, u, mu, Dh))
    out("tau1", tau[0]); out("tau2", tau[1])
    for bundle in (True, False):
        Ci = c.drag_coeff(0.6, rho[0], rho[1], sig, Dh, bundle=bundle)
        out("Ci %s a2=0.6" % ("bundle" if bundle else "pipe"), Ci)
    k, Pr = (0.57, 0.062), (0.87, 1.6)
    lap = math.sqrt(sig / (c.G0 * (rho[0] - rho[1])))
    H1, H2 = c.interphase_conductances(0.6, 0.7, rho, mu, k, Pr, lap)
    print("  // conductances a2=0.6 ur=0.7 rho mu as above k=%r Pr=%r sigma=%r" % (k, Pr, sig))
    out("H1", H1); out("H2", H2)
    KT, nu, om = c.t2_rates_from_conductances(H1, H2, Ts, hfg)
    out("KT", KT); out("nu", nu); out("omega", om)

    print("\n// T9 numbers re-derived in C++ (printed in T9 to 3 digits); full precision here")
    s = c.Sat(6.895e6)
    print("  saturation pair at 6.895 MPa: Ts %.10f, rho_l %.8f, rho_g %.8f, hfg %.6f, sigma %.10f, mu_l %.6e, k_l %.8f"
          % (s.T, s.rl, s.rg, s.hfg, s.sig, s.mul, s.kl))
    q_avg = 2001.7e6 / 15205.0
    for q in (5.0e4, q_avg, 3.0e5):
        row = []
        for law in ("gorenflo", "thom", "jens-lottes"):
            B, m = c.NB_LAWS[law](6.895e6)
            row.append(q / (q / B) ** (1.0 / m) / 1e3)
        d_onb = math.sqrt(8.0 * s.sig * s.T * q / (s.kl * s.hfg * s.rg))
        print("  q = %.1f kW/m2: coefficients [kW/m2K] gorenflo %.6f thom %.6f jens-lottes %.6f; onset superheat %.6f K"
              % (q / 1e3, row[0], row[1], row[2], d_onb))


if __name__ == "__main__":
    main()
