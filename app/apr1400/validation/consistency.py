#!/usr/bin/env python3
"""Consistency checks of the DCD reference state (steady-state.md section 3).

Recomputes every row of the section 3 table with the repository's reference IAPWS-IF97
(the `if97_eval` executable built from tools/if97/if97_eval.cpp over src/eos), prints the
numbers, and compares them with the numbers printed in steady-state.md at the precision
printed there. Exit status 0 if every row is reproduced, 1 if not, 2 on a usage error.

Usage:
    python3 consistency.py PATH/TO/if97_eval [--targets targets.json]

Inputs. steady-state.md section 3 was computed with the metric values printed by the DCD
for A9, A12 and F5 (kg/hr), E2 (degC) and, only in the bisection for the core-exit
temperature, A8 (kcal/kg), and with the US customary values for everything else. The first value column below repeats that choice. The second column
recomputes the row with the US customary values only, which steady-state.md section 1 names
as the reference, so that the effect of the choice is visible (about 0.05 %).

The only tolerance is the printed precision of the number in steady-state.md: a computed
number reproduces a printed number if they differ by at most half of its last digit.
Standard library only.
"""
import argparse
import csv
import io
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import acceptance as acc  # noqa: E402


class IF97:
    """Thin client of the repository's reference IF97 (tools/if97/if97_eval.cpp), SI units."""

    def __init__(self, exe):
        self.exe = str(exe)

    def _run(self, args, line):
        out = subprocess.run([self.exe, *args, "--stdin"], input=line + "\n", capture_output=True, text=True, check=True).stdout
        row = next(csv.DictReader(io.StringIO(out)))
        if row.get("status", "ok") != "ok":
            raise RuntimeError(f"if97_eval {' '.join(args)} {line!r}: status {row.get('status')}")
        return row

    def h(self, p, T):
        """Specific enthalpy [J/kg] at p [Pa], T [K]."""
        return float(self._run(["auto", "pT"], f"{p!r} {T!r}")["h"])

    def rho(self, p, T):
        return float(self._run(["auto", "pT"], f"{p!r} {T!r}")["rho"])

    def psat(self, T):
        return float(self._run(["sat"], repr(T))["psat"])

    def tsat(self, p):
        return float(self._run(["tsat"], repr(p))["Tsat"])

    def sat_h(self, T):
        r = self._run(["sat"], repr(T))
        return float(r["h_l"]), float(r["h_v"])


BASE = {"pressure": "Pa", "power": "W", "temperature": "K", "mass_flow": "kg/s", "volumetric_flow": "m3/s",
        "specific_energy": "J/kg", "dimensionless": "1", "mass": "kg"}


class Inputs:
    """Reference values in coherent SI (Pa, W, K, kg/s), optionally the DCD's metric print for selected IDs."""

    def __init__(self, targets, metric_ids):
        self.t, self.metric = targets, set(metric_ids)

    def __call__(self, qid, unit=None):
        q = self.t.by_id[qid]
        base = BASE[acc.UNITS[q.si_unit][0]]
        if qid in self.metric:
            alt = q.raw["dcd_alt"]
            v = acc.convert(alt["value"], alt["unit"], base)
        else:
            v = acc.convert(q.ref, q.si_unit, base)
        return v if unit is None else acc.convert(v, base, unit)


METRIC_IDS = ("A8", "A9", "A12", "E2", "F5")  # the values section 3 was computed with
MOISTURE = 0.0025  # F13.moist, by weight
BLOWDOWN = 0.002  # F13.blow, of steam flow
HALF_F = 0.5  # rounding of a temperature printed to 1 F


def compute(eos, inp):
    """Every row of steady-state.md section 3. Returns a dict of named numbers."""
    p = inp("A3")  # Pa
    F = lambda f: acc.convert(f, "degF", "K")  # noqa: E731
    T4, T5, T7 = inp("A4"), inp("A5"), inp("A7")
    h = lambda T, pp=p: eos.h(pp, T)  # noqa: E731
    r = {}
    m9 = inp("A9")
    dh = h(T5) - h(T4)
    r["loop_heat_MW"] = m9 * dh / 1e6
    r["loop_heat_vs_A2_pct"] = 100.0 * (r["loop_heat_MW"] / inp("A2", "MW") - 1.0)
    lo = m9 * (h(F(acc.convert(T5, "K", "degF") - HALF_F)) - h(F(acc.convert(T4, "K", "degF") + HALF_F))) / 1e6
    hi = m9 * (h(F(acc.convert(T5, "K", "degF") + HALF_F)) - h(F(acc.convert(T4, "K", "degF") - HALF_F))) / 1e6
    r["loop_heat_low_MW"], r["loop_heat_high_MW"] = lo, hi
    r["loop_heat_pm_pct"] = 100.0 * (hi - lo) / 2.0 / r["loop_heat_MW"]
    r["dh_A1_A12_kJkg"] = inp("A1", "W") / inp("A12") / 1e3
    r["A8_kJkg"] = inp.t.by_id["A8"].ref  # the SI column of section 2.1, always the US value
    r["dh_617_kJkg"] = (h(T7) - h(T4)) / 1e3
    r["dh_617_vs_A8_pct"] = 100.0 * (r["dh_617_kJkg"] / r["A8_kJkg"] - 1.0)
    target = inp("A8")  # J/kg (kcal/kg print in the first column), root of h(T) - h(A4) = A8 by bisection
    a, b = T4, T7 + 5.0
    for _ in range(60):
        mid = 0.5 * (a + b)
        if h(mid) - h(T4) < target:
            a = mid
        else:
            b = mid
    r["T_core_exit_F"] = acc.convert(0.5 * (a + b), "K", "degF")
    rho = eos.rho(p, T4)
    r["Q_gpm"] = acc.convert(m9 / rho, "m3/s", "gpm")
    r["Q_vs_A10_pct"] = 100.0 * (r["Q_gpm"] / acc.convert(inp("A10"), "m3/s", "gpm") - 1.0)
    # steam generator duty from F5, F6, F4, moisture and blowdown
    ps, Tfw, ms = inp("F4"), inp("F6"), inp("F5")
    hf, hg = eos.sat_h(eos.tsat(ps))
    hsteam = (1.0 - MOISTURE) * hg + MOISTURE * hf
    duty = ms * hsteam + BLOWDOWN * ms * hf - (1.0 + BLOWDOWN) * ms * eos.h(ps, Tfw)
    r["sg_duty_MW"] = duty / 1e6
    r["sg_duty_vs_F1_pct"] = 100.0 * (r["sg_duty_MW"] / inp("F1", "MW") - 1.0)
    r["psat_E2_psia"] = acc.convert(eos.psat(inp("E2")), "Pa", "psia")
    r["two_F1_MW"] = 2.0 * inp("F1", "MW")
    r["two_F1_vs_A2_pct"] = 100.0 * (r["two_F1_MW"] / inp("A2", "MW") - 1.0)
    return r


# (key, description, unit, number printed in steady-state.md section 3, last printed digit)
ROWS = [
    ("loop_heat_MW", "A9 (h(A5) - h(A4)) at A3", "MW", 3991.0, 1.0),
    ("loop_heat_vs_A2_pct", "  against A2", "%", -0.22, 0.01),
    ("loop_heat_low_MW", "same, A4 +0.5 F and A5 -0.5 F: low", "MW", 3924.0, 1.0),
    ("loop_heat_high_MW", "same, A4 -0.5 F and A5 +0.5 F: high", "MW", 4059.0, 1.0),
    ("loop_heat_pm_pct", "  half range", "%", 1.7, 0.1),
    ("dh_A1_A12_kJkg", "A1 / A12", "kJ/kg", 195.6, 0.1),
    ("A8_kJkg", "  equal to A8", "kJ/kg", 195.6, 0.1),
    ("dh_617_kJkg", "h(A7) - h(A4) at A3", "kJ/kg", 197.1, 0.1),
    ("dh_617_vs_A8_pct", "  above A8", "%", 0.8, 0.1),
    ("T_core_exit_F", "core-exit temperature that reproduces A8", "F", 616.5, 0.1),
    ("Q_gpm", "A9 as volumetric flow at A4 and A3", "gpm", 446700.0, 100.0),
    ("Q_vs_A10_pct", "  against A10", "%", 0.09, 0.01),
    ("sg_duty_MW", "SG duty from F5, F6, F4, 0.25 % moisture, 0.2 % blowdown", "MW", 2000.3, 0.1),
    ("sg_duty_vs_F1_pct", "  against F1", "%", -0.07, 0.01),
    ("psat_E2_psia", "saturation pressure at E2", "psia", 2248.0, 1.0),
    ("two_F1_MW", "2 x F1", "MW", 4003.0, 1.0),
    ("two_F1_vs_A2_pct", "  against A2", "%", 0.08, 0.01),
]


def reproduces(computed, printed, step):
    return abs(computed - printed) <= 0.5 * step


def run(eos, targets):
    main = compute(eos, Inputs(targets, METRIC_IDS))
    us = compute(eos, Inputs(targets, ()))
    rows = []
    for key, desc, unit, printed, step in ROWS:
        rows.append((desc, unit, main[key], us[key], printed, reproduces(main[key], printed, step)))
    return rows


def render(rows):
    hdr = ("check", "unit", "computed", "US values only", "steady-state.md", "reproduced")
    table = [hdr] + [(d, u, f"{c:.6g}", f"{c2:.6g}", f"{p:g}", "yes" if ok else "NO") for d, u, c, c2, p, ok in rows]
    w = [max(len(r[i]) for r in table) for i in range(len(hdr))]
    out = []
    for k, r in enumerate(table):
        out.append("  ".join(c.ljust(x) for c, x in zip(r, w)).rstrip())
        if k == 0:
            out.append("  ".join("-" * x for x in w))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("if97_eval", help="path of the built if97_eval executable")
    ap.add_argument("--targets", default=str(acc.DEFAULT_TARGETS))
    args = ap.parse_args(argv)
    try:
        targets = acc.Targets.load(args.targets)
        rows = run(IF97(args.if97_eval), targets)
    except (acc.FormatError, OSError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"consistency.py: {e}", file=sys.stderr)
        return 2
    print(render(rows))
    bad = [d.strip() for d, *_, ok in rows if not ok]
    print()
    if bad:
        print("NOT reproduced: " + "; ".join(bad))
        return 1
    print(f"all {len(rows)} numbers of steady-state.md section 3 reproduced at their printed precision")
    return 0


if __name__ == "__main__":
    sys.exit(main())
