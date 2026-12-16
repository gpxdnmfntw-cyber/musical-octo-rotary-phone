#!/usr/bin/env python3
"""Dense-grid cross-check of the C++ reference IF97 (if97_eval) against independent
implementations, and generation of the reference CSV used by tests/eos.

Usage:
  python3 tools/if97/compare_reference.py BUILD/src/eos/if97_eval [--write-csv OUT.csv]
Needs (PyPI): iapws, CoolProp, numpy.

References
  * iapws (IF97 module, functions _Region1/2/2_meta/3/5, _PSat_T, _TSat_P)
  * CoolProp IF97 backend ("IF97::Water"), inputs (p,T); in region 3 CoolProp obtains
    v(p,T) from its own inverse, so deviations there include CoolProp's inverse error
  * IAPWS-95 (CoolProp "HEOS" backend with imposed phase) for the metastable
    extensions, where no IF97 reference values exist; these deviations measure the
    accuracy of the extension, not implementation errors.
Error metric: |x - x_ref| / max(|x_ref|, floor) with floors h,u: 1 kJ/kg,
s: 1 J/(kg K) (h, u, s vanish near the triple point by convention); others relative.

Licensing: iapws (GPL-3.0) and CoolProp (MIT) are used only as external tools at
development time; no code or tables from them are copied into this repository or
linked into any built artefact. Files written by --write-csv contain only numerical
evaluations of the public IAPWS-IF97 standard and carry their provenance header.
"""
import argparse
import csv
import io
import math
import subprocess
import sys

import numpy as np
import CoolProp
import CoolProp.CoolProp as CP
from iapws import iapws97 as m97

PROPS = ["v", "h", "u", "s", "cp", "cv", "w"]
FLOOR = {"h": 1e3, "u": 1e3, "s": 1.0}


def run_cpp(exe, eq, inp, pts):
    data = "\n".join(f"{float(x)!r} {float(y)!r}" for x, y in pts) + "\n"
    out = subprocess.run([exe, eq, inp, "--stdin"], input=data, capture_output=True,
                         text=True, check=True).stdout
    rows = list(csv.DictReader(io.StringIO(out)))
    assert len(rows) == len(pts)
    return rows


def cpp_props(r):
    if r["status"] != "ok":
        return None
    d = {k: float(r[k]) for k in ("rho", "T", "p", "u", "s", "h", "cp", "cv", "w")}
    d["v"] = 1.0 / d["rho"]
    d["validity"] = r["validity"]
    return d


def iapws_props(fn, *args):
    d = fn(*args)
    P = d["P"] * 1e6
    return {"v": d["v"], "h": d["h"] * 1e3, "u": d["h"] * 1e3 - P * d["v"], "s": d["s"] * 1e3,
            "cp": d["cp"] * 1e3, "cv": d["cv"] * 1e3, "w": d["w"], "p": P}


def coolprop_if97(p, T):
    g = lambda k: CP.PropsSI(k, "T", T, "P", p, "IF97::Water")
    try:
        return {"v": 1.0 / g("D"), "h": g("H"), "u": g("U"), "s": g("S"), "cp": g("C"),
                "cv": g("O"), "w": g("A")}
    except ValueError:  # CoolProp rejects some boundary points; counted as skipped
        return None


AS95 = CoolProp.AbstractState("HEOS", "Water")


def iapws95(p, T, rho0):
    """IAPWS-95 state at (p,T) on the branch through rho0 (the IF97 density): Newton on
    p95(rho,T) = p using direct Helmholtz evaluations at (rho,T), so that metastable
    states are not replaced by the stable root. None if it leaves the branch."""
    rho = rho0
    try:
        for _ in range(50):
            AS95.specify_phase(CoolProp.iphase_gas if rho < 322 else CoolProp.iphase_liquid)
            AS95.update(CoolProp.DmassT_INPUTS, rho, T)
            dpdrho = AS95.first_partial_deriv(CoolProp.iP, CoolProp.iDmass, CoolProp.iT)
            if dpdrho <= 0:
                return None
            step = (AS95.p() - p) / dpdrho
            step = max(-0.05 * rho, min(0.05 * rho, step))  # damped: stay on the branch
            rho -= step
            if abs(step) <= 1e-14 * rho:
                break
        else:
            return None
        if abs(rho / rho0 - 1) > 0.3:  # left the IF97 branch: no comparable root
            return None
        AS95.update(CoolProp.DmassT_INPUTS, rho, T)
        return {"v": 1.0 / rho, "h": AS95.hmass(), "u": AS95.umass(), "s": AS95.smass(),
                "cp": AS95.cpmass(), "cv": AS95.cvmass(), "w": AS95.speed_sound()}
    except ValueError:
        return None
    finally:
        AS95.unspecify_phase()


def rel(a, b, k):
    return abs(a - b) / max(abs(b), FLOOR.get(k, 0.0))


def table(title, results):
    """results: dict ref_name -> dict prop -> max error (or None)."""
    print(f"\n#### {title}\n")
    print("| reference | points compared | " + " | ".join(PROPS) + " |")
    print("|---|---|" + "---|" * len(PROPS))
    for ref, (n, errs) in results.items():
        cells = [f"{errs[k]:.1e}" if errs.get(k) is not None else "–" for k in PROPS]
        print(f"| {ref} | {n} | " + " | ".join(cells) + " |")


def compare(title, exe, eq, pts_pT, ref_fns, inp="pT"):
    rows = run_cpp(exe, eq, inp, pts_pT)
    results = {}
    failures = 0
    unstable = sum(1 for r in rows if r["status"] == "ok" and r["validity"] == "unstable")
    for name, fn in ref_fns.items():
        errs = {k: 0.0 for k in PROPS}
        n = 0
        for (x, y), r in zip(pts_pT, rows):
            mine = cpp_props(r)
            if mine is None:
                failures += 1
                continue
            if mine["validity"] == "unstable":
                continue
            ref = fn(mine, x, y)
            if ref is None:
                continue
            n += 1
            for k in PROPS:
                if k in ref and ref[k] is not None and math.isfinite(ref[k]):
                    errs[k] = max(errs[k], rel(mine[k], ref[k], k))
        results[name] = (n, errs)
    note = (f" ({failures} C++ failures)" if failures else "") + (
        f" ({unstable} points flagged unstable, skipped)" if unstable else "")
    table(title + note, results)
    return rows


def cheb(a, b, n):
    t = -np.cos(np.pi * np.arange(n) / (n - 1))
    return a + 0.5 * (b - a) * (t + 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exe")
    ap.add_argument("--n", type=int, default=60, help="grid points per direction")
    ap.add_argument("--write-csv")
    ap.add_argument("--csv-only", action="store_true", help="only write the CSV")
    a = ap.parse_args()
    if a.csv_only:
        write_csv(a.write_csv)
        return 0
    n = a.n
    psat = lambda T: m97._PSat_T(T) * 1e6
    pb23 = lambda T: m97._P23_T(T) * 1e6

    # ---------------- region 1: T in [273.15, 623.15], p in [p_s(T), 100 MPa]
    pts = [(p, T) for T in cheb(273.15, 623.15, n)
           for p in psat(T) * (1 + 1e-9) + (100e6 - psat(T)) * (cheb(0, 1, n) ** 2)]
    compare("Region 1 (stable)", a.exe, "1", pts, {
        "iapws IF97": lambda mn, p, T: iapws_props(m97._Region1, T, p * 1e-6),
        "CoolProp IF97": lambda mn, p, T: coolprop_if97(p, T)})

    # ---------------- region 2: T in [273.15, 1073.15], p in [1 Pa, p_max(T)] (log)
    def p2max(T):
        return psat(T) if T <= 623.15 else (pb23(T) if T <= 863.15 else 100e6)
    pts = [(p, T) for T in cheb(273.15, 1073.15, n)
           for p in np.exp(cheb(math.log(1.0), math.log(p2max(T) * (1 - 1e-9)), n))]
    compare("Region 2 (stable)", a.exe, "2", pts, {
        "iapws IF97": lambda mn, p, T: iapws_props(m97._Region2, T, p * 1e-6),
        "CoolProp IF97": lambda mn, p, T: coolprop_if97(p, T)})

    # ---------------- region 3: T in [623.15, 863.15], p in [p_B23(T), 100 MPa]
    pts = []
    for T in cheb(623.15, 863.15, n):
        for p in cheb(pb23(T) * (1 + 1e-9), 100e6, n):
            if T < 647.096 and abs(p / psat(T) - 1) < 1e-6:
                continue
            pts.append((p, T))
    compare("Region 3 (stable; C++ solves rho(p,T))", a.exe, "3", pts, {
        "iapws IF97 at C++ rho": lambda mn, p, T: iapws_props(m97._Region3, mn["rho"], T),
        "CoolProp IF97 at (p,T)": lambda mn, p, T: coolprop_if97(p, T)})

    # ---------------- region 5: T in [1073.15, 2273.15], p in [1 Pa, 50 MPa]
    pts = [(p, T) for T in cheb(1073.15 * (1 + 1e-9), 2273.15, n)
           for p in np.exp(cheb(0.0, math.log(50e6), n))]
    compare("Region 5 (stable)", a.exe, "5", pts, {
        "iapws IF97": lambda mn, p, T: iapws_props(m97._Region5, T, p * 1e-6),
        "CoolProp IF97": lambda mn, p, T: coolprop_if97(p, T)})

    # ---------------- region 2 metastable supplementary equation in its domain
    pts = []
    for p in np.exp(cheb(math.log(psat(273.16)), math.log(10e6), n)):
        Ts = m97._TSat_P(p * 1e-6)
        for T in cheb(max(273.15, Ts - 80.0), Ts * (1 - 1e-9), n):
            pts.append((p, T))
    rows = run_cpp(a.exe, "2m", "pT", pts)
    pts = [pt for pt, r in zip(pts, rows) if r["validity"] == "metastable"]
    compare("Region 2 metastable-vapour equation, its whole domain", a.exe, "2m", pts, {
        "iapws IF97": lambda mn, p, T: iapws_props(m97._Region2_meta, T, p * 1e-6)})
    # Accuracy of the metastable extensions vs IAPWS-95, banded by subcooling.
    ref95 = {"IAPWS-95": lambda mn, p, T: iapws95(p, T, mn["rho"])}
    sub = lambda pt: m97._TSat_P(pt[0] * 1e-6) - pt[1]
    for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 80)):
        band = [pt for pt in pts if lo <= sub(pt) < hi]
        compare(f"Metastable vapour, subcooling {lo}-{hi} K, p <= 10 MPa: region-2 "
                "supplementary equation", a.exe, "2m", band, ref95)
        compare(f"Metastable vapour, subcooling {lo}-{hi} K, p <= 10 MPa: region-2 basic "
                "equation", a.exe, "2", band, ref95)
    # Baseline: IF97 vs IAPWS-95 in the stable states next to saturation.
    base = [(p, T) for p in np.exp(cheb(math.log(psat(273.16)), math.log(10e6), n))
            for T in m97._TSat_P(p * 1e-6) + cheb(0.0, 5.0, n // 4)[1:]]
    compare("Baseline: stable vapour, superheat 0-5 K, p <= 10 MPa: region 2", a.exe, "2",
            base, ref95)
    base = [(p, T) for p in np.exp(cheb(math.log(1e4), math.log(psat(623.15)), n))
            for T in m97._TSat_P(p * 1e-6) - cheb(0.0, 5.0, n // 4)[1:]]
    compare("Baseline: stable liquid, subcooling 0-5 K: region 1", a.exe, "1", base, ref95)
    # Above 10 MPa only the basic equation is available.
    pts = [(p, T) for p in cheb(10e6, psat(623.15) * (1 - 1e-6), n // 2)
           for T in m97._TSat_P(p * 1e-6) - cheb(0.0, 15.0, n // 2)[1:]]
    for lo, hi in ((0, 5), (5, 15.01)):
        band = [pt for pt in pts if lo <= sub(pt) < hi]
        compare(f"Metastable vapour, subcooling {lo}-{hi:.0f} K, 10 MPa < p < 16.5 MPa: "
                "region-2 basic equation", a.exe, "2", band, ref95)

    # ---------------- metastable liquid (region 1) vs IAPWS-95, banded by superheat
    pts = [(p, T) for p in np.exp(cheb(math.log(1e4), math.log(psat(623.15)), n))
           for T in m97._TSat_P(p * 1e-6) + cheb(0.0, 60.0, n)[1:] if T <= 623.15]
    rows = run_cpp(a.exe, "1", "pT", pts)
    n_all = len(pts)
    pts = [pt for pt, r in zip(pts, rows) if r["validity"] == "metastable"]
    print(f"\n(metastable liquid: {len(pts)} of {n_all} sampled states with superheat "
          "0-60 K are flagged metastable; the rest extrapolated/unstable)")
    sup = lambda pt: pt[1] - m97._TSat_P(pt[0] * 1e-6)
    for lo, hi in ((0, 5), (5, 20), (20, 60)):
        band = [pt for pt in pts if lo < sup(pt) <= hi]
        compare(f"Metastable liquid, superheat {lo}-{hi} K: region 1", a.exe, "1", band, ref95)
    band = [(p, T) for T in cheb(280.0, 400.0, n // 2) for p in cheb(-20e6, 0.0, n // 2)]
    compare("Liquid under tension, -20 MPa <= p <= 0, 280-400 K: region 1", a.exe, "1", band,
            ref95)

    # ---------------- region 4: p_s(T) and T_s(p) (C++ "sat" mode)
    Ts = list(cheb(273.15, 647.096, 400))
    out = subprocess.run([a.exe, "sat", "--stdin"], input="\n".join(repr(float(t)) for t in Ts) + "\n",
                         capture_output=True, text=True, check=True).stdout
    sat = list(csv.DictReader(io.StringIO(out)))
    e_ia = max(abs(float(r["psat"]) / (m97._PSat_T(T) * 1e6) - 1) for r, T in zip(sat, Ts))
    e_cp = max(abs(float(r["psat"]) / CP.PropsSI("P", "T", T, "Q", 0, "IF97::Water") - 1)
               for r, T in zip(sat, Ts))
    ps = [float(r["psat"]) for r in sat]
    out = subprocess.run([a.exe, "tsat", "--stdin"], input="\n".join(map(repr, ps)) + "\n",
                         capture_output=True, text=True, check=True).stdout
    tsat = [float(r["Tsat"]) for r in csv.DictReader(io.StringIO(out))]
    f_ia = max(abs(t / m97._TSat_P(p * 1e-6) - 1) for t, p in zip(tsat, ps) if p < 22.0e6)
    def cp_tsat(p):
        try:
            return CP.PropsSI("T", "P", p, "Q", 0, "IF97::Water")
        except ValueError:  # outside CoolProp's range (below the triple-point pressure)
            return None
    f_cp = max(abs(t / cp_tsat(p) - 1) for t, p in zip(tsat, ps)
               if p < 22.0e6 and cp_tsat(p) is not None)
    print("\n#### Region 4 (400 Chebyshev points in T)\n")
    print("| reference | p_s(T) | T_s(p) |\n|---|---|---|")
    print(f"| iapws IF97 | {e_ia:.1e} | {f_ia:.1e} |")
    print(f"| CoolProp IF97 | {e_cp:.1e} | {f_cp:.1e} |")

    if a.write_csv:
        write_csv(a.write_csv)


SEED = 1997


def provenance_header():
    import datetime
    import os
    import iapws
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        rev = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", here],
                               capture_output=True, text=True).stdout.strip()
        rev += " (with local changes to tools/if97)" if dirty else ""
    except (OSError, subprocess.CalledProcessError):
        rev = "unknown"
    lines = [
        "IAPWS-IF97 reference values for tests/eos/test_if97_reference.cpp.",
        "Standard: IAPWS R7-97(2012), Revised Release on the IAPWS Industrial Formulation",
        "  1997 for the Thermodynamic Properties of Water and Steam (public standard).",
        f"Generator: tools/if97/compare_reference.py --write-csv, git commit {rev},",
        f"  generated {datetime.date.today().isoformat()}.",
        f"Computed with: iapws {iapws.__version__} (Python, PyPI; GPL-3.0), functions",
        "  _Region1, _Region2, _Region2_meta, _Region3, _Region5, _PSat_T of iapws.iapws97.",
        "  CoolProp is not used for this file.",
        "Terms: the values are numerical evaluations of the public IAPWS-IF97 equations",
        "  computed with the named package used as an external tool at development time;",
        "  no code or tables of the package are copied. Provided under the repository's",
        "  MIT licence.",
        "Processing: package outputs converted to SI (MPa -> Pa, kJ/kg -> J/kg,",
        "  kJ/(kg K) -> J/(kg K)); u = h - p v; written with repr() (17 significant digits).",
        f"Sampling (numpy default_rng, seed {SEED}), uniform in the stated variable:",
        "  eq 1: 60 states, T in [273.15, 623.15] K, p in [p_s(T), 100 MPa];",
        "  eq 2: 60 states, T in [273.15, 1073.15] K, ln p in [0, ln p_max(T)],",
        "        p_max = p_s(T) | p_B23(T) | 100 MPa;",
        "  eq 6 (region-2 metastable equation): 40 states, ln p in [ln 1e3, ln 1e7] Pa,",
        "        T = T_s(p) - [0, 15] K;",
        "  eq 3: 60 states, T in [623.15, 863.15] K, rho in [100, 750] kg/m^3 (p computed);",
        "  eq 5: 40 states, T in [1073.15, 2273.15] K, ln p in [0, ln 5e7] Pa;",
        "  eq 4 (saturation p_s(T)): 40 states, T = linspace(273.15, 647.0, 40) K.",
        "Columns: eq, p [Pa], T [K], rho [kg/m^3] (eq 3 input; 0 otherwise), v [m^3/kg],",
        "  h [J/kg], u [J/kg], s [J/(kg K)], cp, cv [J/(kg K)], w [m/s]; eq 4 rows carry",
        "  p = p_s(T) and zeros elsewhere.",
    ]
    return "".join(f"# {l}\n" for l in lines)


def write_csv(path):
    """Reference values from the iapws package for tests/eos/test_if97_reference.cpp."""
    rng = np.random.default_rng(SEED)
    rows = []
    def add(eq, fn, p, T, rho=None):
        d = iapws_props(fn, *( (rho, T) if rho is not None else (T, p * 1e-6)))
        rows.append([eq, d["p"] if rho is not None else p, T, rho if rho is not None else 0.0]
                    + [d[k] for k in PROPS])
    psat = lambda T: m97._PSat_T(T) * 1e6
    for _ in range(60):
        T = rng.uniform(273.15, 623.15)
        add(1, m97._Region1, rng.uniform(psat(T), 100e6), T)
    for _ in range(60):
        T = rng.uniform(273.15, 1073.15)
        pmax = psat(T) if T <= 623.15 else (m97._P23_T(T) * 1e6 if T <= 863.15 else 100e6)
        add(2, m97._Region2, math.exp(rng.uniform(0.0, math.log(pmax))), T)
    for _ in range(40):
        p = math.exp(rng.uniform(math.log(1e3), math.log(10e6)))
        T = m97._TSat_P(p * 1e-6) - rng.uniform(0.0, 15.0)
        add(6, m97._Region2_meta, p, T)
    for _ in range(60):
        add(3, m97._Region3, 0.0, rng.uniform(623.15, 863.15), rho=rng.uniform(100, 750))
    for _ in range(40):
        add(5, m97._Region5, math.exp(rng.uniform(0.0, math.log(50e6))),
            rng.uniform(1073.15, 2273.15))
    for T in np.linspace(273.15, 647.0, 40):
        rows.append([4, m97._PSat_T(T) * 1e6, T, 0.0] + [0.0] * len(PROPS))
    with open(path, "w") as f:
        f.write(provenance_header())
        f.write("eq,p,T,rho," + ",".join(PROPS) + "\n")
        for r in rows:
            f.write(",".join(repr(float(x)) if i else str(int(x)) for i, x in enumerate(r))
                    + "\n")
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    sys.exit(main())
