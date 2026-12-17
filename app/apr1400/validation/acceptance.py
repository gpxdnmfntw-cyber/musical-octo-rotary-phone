#!/usr/bin/env python3
"""Acceptance checker for the APR1400 DCD steady state (WP-ACC, decisions D21 and D28).

Reads a results file of model values keyed by target ID, applies the metric of
steady-state.md section 4 to the targets in targets.json, judges the evidence of section
4.4 that the driver writes, prints one line per quantity and the gate verdict (M1 or M2,
section 4.5), and exits nonzero unless the gate passes.

The only tolerance is the D21 rule. A class P, G or C quantity passes if
    |x - x_ref| / s < 0.01     or     |x - x_ref| <= r,
with s the scale of the quantity (section 4.2) and r half the last printed digit of the
reference value in the reference unit. Section 4.4 is judged with the same tolerances:
duration >= 10 x the longest reference time, every class P and C drift <= one tenth of the
tolerance. A calibrated parameter is admissible iff it is finite and inside the interval
declared in targets.json (D28). No other threshold exists in this file.

Usage:
    python3 acceptance.py RESULTS.json [--gate M1|M2] [--targets targets.json] [--quiet]
    python3 acceptance.py RESULTS.json --quantities-only [--gate M1|M2]
Exit status: 0 gate passes, 1 gate fails, 2 unreadable or malformed input,
3 --quantities-only with no failed quantity or parameter (not a gate verdict).
Standard library only. The file formats are described in acceptance.md.
"""
import argparse
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_TARGETS = HERE / "targets.json"
GATES = ("M1", "M2")
CLASSES = ("I", "C", "P", "G", "R")
GATED = ("P", "G")  # the classes the 1 % claim is about (steady-state.md section 4.5)
DECIDING = ("P", "G", "C")  # classes whose comparison decides the gate (D28: a class C miss fails)
SCALED = DECIDING  # classes that must have a D21 scale (D28 decision 4)
RULE_FRACTION = 0.01  # D21: error below 1 % of the scale
DRIFT_FRACTION = 0.1  # D21 section 4.4: drift within one tenth of the tolerance
DURATION_FACTOR = 10.0  # D21 section 4.4: ten times the longest reference time
CERT_STATUSES = ("certified", "not_certified", "stalled")  # D24 section 6
REFERENCE_TIMES = {"M1": ("loop_transit", "fuel_rod"), "M2": ("loop_transit", "fuel_rod", "sg_secondary_residence")}
EXIT_QUANTITIES_ONLY = 3  # --quantities-only never returns the status of a passed gate

# --------------------------------------------------------------------------------------
# Units. Exact definitions only: international pound, foot, inch, standard gravity,
# international table Btu and kilocalorie, US liquid gallon, mechanical horsepower.
# si_value = (value + offset) * factor; a difference of two values scales with factor only.
# --------------------------------------------------------------------------------------
LBM = 0.45359237  # kg
FT = 0.3048  # m
IN = 0.0254  # m
G0 = 9.80665  # m/s^2
LBF = LBM * G0  # N
BTU = 1055.05585262  # J, international table
KCAL = 4186.8  # J, international table
GAL = 3.785411784e-3  # m^3, US liquid gallon
HR = 3600.0  # s
FT2 = FT * FT
PSI = LBF / (IN * IN)  # Pa

UNITS = {
    # name: (dimension, factor to the coherent SI unit, offset added before the factor)
    "1": ("dimensionless", 1.0, 0.0),
    "%": ("dimensionless", 0.01, 0.0),
    "count": ("count", 1.0, 0.0),
    "W": ("power", 1.0, 0.0),
    "kW": ("power", 1e3, 0.0),
    "MW": ("power", 1e6, 0.0),
    "MWt": ("power", 1e6, 0.0),
    "hp": ("power", 550.0 * FT * LBF, 0.0),
    "Btu/hr": ("power", BTU / HR, 0.0),
    "kcal/hr": ("power", KCAL / HR, 0.0),
    "Pa": ("pressure", 1.0, 0.0),
    "kPa": ("pressure", 1e3, 0.0),
    "MPa": ("pressure", 1e6, 0.0),
    "psi": ("pressure", PSI, 0.0),
    "psia": ("pressure", PSI, 0.0),
    "psid": ("pressure", PSI, 0.0),
    "kg/cm2A": ("pressure", G0 * 1e4, 0.0),
    "K": ("temperature", 1.0, 0.0),
    "degC": ("temperature", 1.0, 273.15),
    "degF": ("temperature", 5.0 / 9.0, 459.67),
    "kg/s": ("mass_flow", 1.0, 0.0),
    "kg/hr": ("mass_flow", 1.0 / HR, 0.0),
    "lbm/hr": ("mass_flow", LBM / HR, 0.0),
    "m3/s": ("volumetric_flow", 1.0, 0.0),
    "gpm": ("volumetric_flow", GAL / 60.0, 0.0),
    "L/min": ("volumetric_flow", 1e-3 / 60.0, 0.0),
    "J/kg": ("specific_energy", 1.0, 0.0),
    "kJ/kg": ("specific_energy", 1e3, 0.0),
    "Btu/lbm": ("specific_energy", BTU / LBM, 0.0),
    "kcal/kg": ("specific_energy", KCAL, 0.0),
    "kg/m2s": ("mass_flux", 1.0, 0.0),
    "lbm/hr-ft2": ("mass_flux", LBM / HR / FT2, 0.0),
    "m/s": ("velocity", 1.0, 0.0),
    "ft/s": ("velocity", FT, 0.0),
    "kW/m2": ("heat_flux", 1e3, 0.0),
    "Btu/hr-ft2": ("heat_flux", BTU / HR / FT2, 0.0),
    "kW/m": ("linear_power", 1e3, 0.0),
    "kW/ft": ("linear_power", 1e3 / FT, 0.0),
    "W/cm": ("linear_power", 1e2, 0.0),
    "m": ("length", 1.0, 0.0),
    "cm": ("length", 1e-2, 0.0),
    "mm": ("length", 1e-3, 0.0),
    "ft": ("length", FT, 0.0),
    "in": ("length", IN, 0.0),
    "m2": ("area", 1.0, 0.0),
    "ft2": ("area", FT2, 0.0),
    "m3": ("volume", 1.0, 0.0),
    "ft3": ("volume", FT * FT2, 0.0),
    "kg": ("mass", 1.0, 0.0),
    "lbm": ("mass", LBM, 0.0),
    "kg-m2": ("inertia", 1.0, 0.0),
    "lbm-ft2": ("inertia", LBM * FT2, 0.0),
    "rad/s": ("angular_speed", 1.0, 0.0),
    "rpm": ("angular_speed", 2.0 * math.pi / 60.0, 0.0),
    "kW/m2K": ("heat_transfer_coefficient", 1e3, 0.0),
    "Btu/hr-ft2-degF": ("heat_transfer_coefficient", BTU / HR / FT2 * 9.0 / 5.0, 0.0),
}


class FormatError(Exception):
    """A target or results file is unreadable or malformed (exit status 2)."""


def _unit(name):
    try:
        return UNITS[name]
    except KeyError:
        raise FormatError(f"unknown unit '{name}'") from None


def convert(value, frm, to):
    """Convert a value (not a difference) between two units of the same dimension."""
    d1, f1, o1 = _unit(frm)
    d2, f2, o2 = _unit(to)
    if d1 != d2:
        raise FormatError(f"cannot convert {frm} ({d1}) to {to} ({d2})")
    return ((value + o1) * f1) / f2 - o2


def convert_step(step, frm, to):
    """Convert a difference (a print step, a scale) between two units of one dimension."""
    d1, f1, _ = _unit(frm)
    d2, f2, _ = _unit(to)
    if d1 != d2:
        raise FormatError(f"cannot convert {frm} ({d1}) to {to} ({d2})")
    return step * f1 / f2


# --------------------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------------------
class Quantity:
    """One target quantity with everything the rule needs, in the SI unit of the file."""

    def __init__(self, raw, scales):
        self.raw = raw
        self.id = raw["id"]
        self.name = raw["name"]
        self.si_unit = raw["si_unit"]
        self.ref = raw["si_value"]
        self.classes = raw["class"]
        self.derived_from = raw.get("difference_of")
        # r: half the last printed digit of the reference value, in SI.
        self.rounding = 0.5 * convert_step(raw["print_step"], raw["dcd_unit"], self.si_unit)
        self.dcd_unit = raw["dcd_unit"]
        kind = raw["scale"]
        if kind == "none":  # D28: no D21 scale (secondary pressures); difference printed, no percent error
            self.scale = None
        elif kind == "self":
            self.scale = abs(self.ref)
        else:
            s = scales[kind]
            self.scale = convert_step(s["value"], s["unit"], self.si_unit)

    def klass(self, gate):
        return self.classes[gate]


class Targets:
    def __init__(self, data):
        self.data = data
        scales = data["scales"]
        self.quantities = [Quantity(q, scales) for q in data["quantities"]]
        self.by_id = {q.id: q for q in self.quantities}
        if len(self.by_id) != len(self.quantities):
            raise FormatError("duplicate quantity id in targets file")
        for q in self.quantities:  # a difference is formed in the unit of its operands, then expressed in its own
            if q.derived_from:
                try:
                    q.operand_factor = convert_step(1.0, self.by_id[q.derived_from[0]].si_unit, q.si_unit)
                except KeyError as e:
                    raise FormatError(f"{q.id}: unknown operand {e}") from None
        self.parameters = {p["id"]: p for p in data["calibrated_parameters"]}
        for q in self.quantities:
            for g in GATES:
                if q.klass(g) in SCALED and q.scale is None:
                    raise FormatError(f"{q.id}: class {q.klass(g)} at {g} needs a scale (D28)")

    @classmethod
    def load(cls, path=DEFAULT_TARGETS):
        try:
            with open(path, encoding="utf-8") as f:
                return cls(json.load(f))
        except (OSError, ValueError, KeyError) as e:
            raise FormatError(f"cannot read targets file {path}: {e}") from e

    def active(self, gate):
        """Quantities that exist at the gate, in file order."""
        return [q for q in self.quantities if q.klass(gate) in CLASSES]

    def parameters_at(self, gate):
        return [p for p in self.data["calibrated_parameters"] if gate in p["gates"]]


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------
def _number(v, where):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise FormatError(f"{where}: expected a number, got {v!r}")
    return float(v)


def _optional_number(v, where):
    """A number computed by the run, or None for JSON null: 'not available' (D48, ADR 0048 decision 3)."""
    return None if v is None else _number(v, where)


class Results:
    """quantities: ID -> SI value; parameters: ID -> (value, admissible flag or None)."""

    def __init__(self, data, targets):
        if not isinstance(data, dict) or "quantities" not in data:
            raise FormatError("results file must be an object with a 'quantities' member")
        self.gate = data.get("gate")
        self.quantities = {}
        for k, v in data["quantities"].items():
            if k not in targets.by_id:
                raise FormatError(f"quantities: unknown ID '{k}'")
            if targets.by_id[k].derived_from:
                raise FormatError(f"quantities: '{k}' is derived and must not be given")
            self.quantities[k] = _number(v, f"quantities.{k}")
        self.parameters = {}
        for k, v in data.get("calibrated", {}).items():
            if k not in targets.parameters:
                raise FormatError(f"calibrated: unknown parameter '{k}'")
            if isinstance(v, dict):
                flag = v.get("admissible")
                if flag is not None and not isinstance(flag, bool):
                    raise FormatError(f"calibrated.{k}.admissible must be true or false")
                self.parameters[k] = (_number(v.get("value"), f"calibrated.{k}.value"), flag)
            else:
                self.parameters[k] = (_number(v, f"calibrated.{k}"), None)
        self.steady = parse_steady_state(data.get("steady_state"), targets)

    @classmethod
    def load(cls, path, targets):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            raise FormatError(f"cannot read results file {path}: {e}") from e
        return cls(data, targets)

    def value(self, q):
        """Model value of a quantity, or None when absent. Differences are formed here."""
        if q.derived_from:
            a, b = q.derived_from
            if a in self.quantities and b in self.quantities:
                return (self.quantities[a] - self.quantities[b]) * q.operand_factor
            return None
        return self.quantities.get(q.id)


def _count(v, where):
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise FormatError(f"{where}: expected a non-negative integer, got {v!r}")
    return v


def _member(obj, key, where):
    if key not in obj:
        raise FormatError(f"{where}: missing '{key}'")
    return obj[key]


def parse_steady_state(steady, targets):
    """The evidence of section 4.4 (D28 decision 5). None if absent; members absent stay None.

    certificate:    status (D24 section 6), repeated_solves, max_scaled_residual = max |F_i|/(gamma_n T_i)
    null_transient: duration, reference_times {loop_transit, fuel_rod[, sg_secondary_residence]},
                    slab_size, time_degree, max_visible_growth_rate (D26), slabs,
                    initial_guess_returns, drift {ID: largest absolute drift, SI unit of the ID}
    Booleans are not evidence: the version 1 members residual_root / null_transient = true are rejected."""
    if steady is None:
        return None
    if not isinstance(steady, dict):
        raise FormatError("steady_state must be an object")
    if "residual_root" in steady or isinstance(steady.get("null_transient"), bool):
        raise FormatError("steady_state: booleans are not evidence (D28); write 'certificate' and 'null_transient'")
    unknown = set(steady) - {"certificate", "null_transient"}
    if unknown:
        raise FormatError(f"steady_state: unknown members {sorted(unknown)}")
    out = {"certificate": None, "null_transient": None}
    c = steady.get("certificate")
    if c is not None:
        w = "steady_state.certificate"
        if not isinstance(c, dict):
            raise FormatError(f"{w} must be an object")
        status = _member(c, "status", w)
        if status not in CERT_STATUSES:
            raise FormatError(f"{w}.status must be one of {', '.join(CERT_STATUSES)}, got {status!r}")
        out["certificate"] = {"status": status,
                              "repeated_solves": _count(_member(c, "repeated_solves", w), f"{w}.repeated_solves"),
                              "max_scaled_residual": _optional_number(_member(c, "max_scaled_residual", w),
                                                                        f"{w}.max_scaled_residual")}
    n = steady.get("null_transient")
    if n is not None:
        w = "steady_state.null_transient"
        if not isinstance(n, dict):
            raise FormatError(f"{w} must be an object")
        rt = _member(n, "reference_times", w)
        if not isinstance(rt, dict):
            raise FormatError(f"{w}.reference_times must be an object")
        drift = _member(n, "drift", w)
        if not isinstance(drift, dict):
            raise FormatError(f"{w}.drift must be an object")
        for k in drift:
            if k not in targets.by_id:
                raise FormatError(f"{w}.drift: unknown ID '{k}'")
        out["null_transient"] = {
            "duration": _number(_member(n, "duration", w), f"{w}.duration"),
            "reference_times": {k: _number(v, f"{w}.reference_times.{k}") for k, v in rt.items()},
            "slab_size": _number(_member(n, "slab_size", w), f"{w}.slab_size"),
            "time_degree": _count(_member(n, "time_degree", w), f"{w}.time_degree"),
            "max_visible_growth_rate": _number(_member(n, "max_visible_growth_rate", w), f"{w}.max_visible_growth_rate"),
            "slabs": _count(_member(n, "slabs", w), f"{w}.slabs"),
            "initial_guess_returns": _count(_member(n, "initial_guess_returns", w), f"{w}.initial_guess_returns"),
            "drift": {k: _number(v, f"{w}.drift.{k}") for k, v in drift.items()},
        }
    return out


# --------------------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------------------
def passes(x, ref, scale, rounding):
    """D21: error below 1 % of the scale, or within the rounding of the printed value."""
    d = abs(x - ref)
    return d / scale < RULE_FRACTION or d <= rounding


def tolerance(q):
    """The D21 tolerance of a quantity with a scale: max(1 % of the scale, rounding)."""
    return max(RULE_FRACTION * q.scale, q.rounding)


class Row:
    def __init__(self, q, cls, x):
        self.q, self.cls, self.x = q, cls, x
        self.ref, self.scale, self.rounding = q.ref, q.scale, q.rounding
        self.diff = None if x is None else x - q.ref
        self.diff_dcd = None if x is None else convert_step(self.diff, q.si_unit, q.dcd_unit)
        if q.scale is None:  # scale 'none' (D28): only class I and R, no percent error
            self.err, self.tol, self.within = None, None, None
        else:
            self.err = None if x is None else abs(x - q.ref) / q.scale
            self.tol = tolerance(q)
            self.within = None if x is None else passes(x, q.ref, q.scale, q.rounding)
        if cls in GATED:
            self.status = "MISSING" if x is None else ("PASS" if self.within else "FAIL")
        elif cls == "C":  # D28 decision 1: an equation of the solved system; a miss fails the gate
            self.status = "MISSING" if x is None else ("calib. met" if self.within else "calib. off")
        elif cls == "I":
            self.status = "input"
        else:
            self.status = "reported"
        self.fails = cls in DECIDING and not self.within


def interval_text(adm):
    lo, hi = adm.get("lower"), adm.get("upper")
    left = "(-inf" if lo is None else ("[" if adm.get("lower_closed") else "(") + (lo if isinstance(lo, str) else f"{lo:g}")
    right = "inf)" if hi is None else (hi if isinstance(hi, str) else f"{hi:g}") + ("]" if adm.get("upper_closed") else ")")
    return f"{left}, {right}"


def parameter_state(p, entry):
    """'ok', 'MISSING', 'INADMISSIBLE' or 'INTERVAL NOT SUPPLIED' (D28 decision 3).

    Admissible iff finite and inside the declared interval, compared exactly. The driver's own
    'admissible: false' also fails; its 'true' does not override the interval."""
    if entry is None:
        return "MISSING"
    value, flag = entry
    adm = p["admissible"]
    lo, hi = adm.get("lower"), adm.get("upper")
    if isinstance(lo, str) or isinstance(hi, str):
        return "INTERVAL NOT SUPPLIED"
    if flag is False or not math.isfinite(value):
        return "INADMISSIBLE"
    if lo is not None and not (value >= lo if adm.get("lower_closed") else value > lo):
        return "INADMISSIBLE"
    if hi is not None and not (value <= hi if adm.get("upper_closed") else value < hi):
        return "INADMISSIBLE"
    return "ok"


def judge_steady_state(steady, targets, gate):
    """Section 4.4 from the evidence (D28 decision 5). Returns (shown, failures, notes)."""
    if steady is None or steady["certificate"] is None or steady["null_transient"] is None:
        missing = "steady_state" if steady is None else " and ".join(
            k for k in ("certificate", "null_transient") if steady[k] is None)
        return False, [f"section 4.4 not shown ({missing} absent)"], []
    fails, notes = [], []
    c = steady["certificate"]
    if c["status"] != "certified":
        fails.append(f"4.4 item 1: certificate status {c['status']}")
    elif c["max_scaled_residual"] is None:  # D48: null is not available; a certified file is expected to have it
        fails.append("4.4 item 1: certificate status certified but max_scaled_residual not available (null)")
    n = steady["null_transient"]
    times = {}
    for k in REFERENCE_TIMES[gate]:
        if k not in n["reference_times"]:
            fails.append(f"4.4 item 2: reference time '{k}' not shown")
        else:
            times[k] = n["reference_times"][k]
    if times:
        longest = max(times.values())
        need = DURATION_FACTOR * longest
        if not (n["duration"] >= need):
            fails.append(f"4.4 item 2: duration {n['duration']:.6g} s < {DURATION_FACTOR:g} x {longest:.6g} s")
        notes.append(f"duration {n['duration']:.6g} s, required {need:.6g} s (10 x {max(times, key=times.get)})")
    for q in targets.active(gate):
        if q.klass(gate) not in ("P", "C"):
            continue
        if q.id not in n["drift"]:
            fails.append(f"4.4 item 2: drift of {q.id} not shown")
            continue
        d = n["drift"][q.id]
        limit = DRIFT_FRACTION * tolerance(q)
        if not (abs(d) <= limit):
            fails.append(f"4.4 item 2: drift of {q.id} {abs(d):.6g} {q.si_unit} > one tenth of the tolerance, {limit:.6g}")
    return True, fails, notes


class Report:
    def __init__(self, targets, results, gate, quantities_only=False):
        self.gate = gate
        self.quantities_only = quantities_only
        self.rows = [Row(q, q.klass(gate), results.value(q)) for q in targets.active(gate)]
        self.skipped = [q.id for q in targets.quantities if q.klass(gate) not in CLASSES]
        self.params = [(p, results.parameters.get(p["id"]), parameter_state(p, results.parameters.get(p["id"])))
                       for p in targets.parameters_at(gate)]
        self.steady = results.steady
        self.failed_quantities = [r.q.id for r in self.rows if r.fails]
        self.failed_parameters = [p["id"] for p, _, s in self.params if s != "ok"]
        if quantities_only:
            self.steady_shown, self.steady_failures, self.steady_notes = False, [], []
        else:
            self.steady_shown, self.steady_failures, self.steady_notes = judge_steady_state(results.steady, targets, gate)
        self.steady_failed = bool(self.steady_failures)
        self.passed = (not quantities_only) and not (self.failed_quantities or self.failed_parameters or self.steady_failed)

    def exit_status(self):
        if self.quantities_only:
            return 1 if (self.failed_quantities or self.failed_parameters) else EXIT_QUANTITIES_ONLY
        return 0 if self.passed else 1


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------
def _fmt(v):
    return "-" if v is None else f"{v:.6g}"


def render(report, quiet=False):
    lines = []
    hdr = ("ID", "cls", "quantity", "unit", "value", "reference", "error", "err/scale", "tol", "status")
    table = [hdr]
    for r in report.rows:
        if quiet and r.status in ("PASS", "input", "reported", "calib. met"):
            continue
        if r.scale is None:  # scale 'none': the difference in SI and in the DCD unit, no percent error
            diff = "-" if r.diff is None else f"{r.diff:.6g} ({r.diff_dcd:.6g} {r.q.dcd_unit})"
            errc = "no scale"
        else:
            diff = _fmt(r.diff)
            errc = "-" if r.err is None else f"{100 * r.err:.3f} %"
        table.append((r.q.id, r.cls, r.q.name[:44], r.q.si_unit, _fmt(r.x), _fmt(r.ref),
                      diff, errc, _fmt(r.tol) if r.cls in DECIDING else "-", r.status))
    widths = [max(len(row[i]) for row in table) for i in range(len(hdr))]
    for k, row in enumerate(table):
        lines.append("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
        if k == 0:
            lines.append("  ".join("-" * w for w in widths))
    lines.append("")
    lines.append(f"Calibrated parameters at {report.gate} (admissible: finite and inside the declared interval, D28)")
    idw = max(len(p["id"]) for p, _, _ in report.params)
    namew = max(len(p["name"]) for p, _, _ in report.params)
    for p, entry, state in report.params:
        v = "-" if entry is None else _fmt(entry[0])
        lines.append(f"  {p['id']:<{idw}} {p['name']:<{namew}} {v:>10} {p['unit']:<8} "
                     f"{interval_text(p['admissible']):<22} {state}")
    lines.append("")
    if report.quantities_only:
        lines.append("Steadiness (section 4.4): not evaluated (--quantities-only).")
    elif not report.steady_shown:
        lines.append("Steadiness (section 4.4): fail: section 4.4 not shown (no evidence in the results file, D28).")
    else:
        c, n = report.steady["certificate"], report.steady["null_transient"]
        lines.append(f"Steadiness (section 4.4): certificate {c['status']}, repeated solves {c['repeated_solves']}, "
                     f"max |F_i|/(gamma_n T_i) {'n/a' if c['max_scaled_residual'] is None else format(c['max_scaled_residual'], '.3g')}; null transient: "
                     f"slab size {n['slab_size']:.6g} s, N_t {n['time_degree']}, largest visible growth rate "
                     f"{n['max_visible_growth_rate']:.6g} 1/s, {n['slabs']} slabs, {n['initial_guess_returns']} initial-guess returns.")
        for note in report.steady_notes:
            lines.append(f"  {note}")
        lines.append("  Growth rates above the largest visible one are not tested by the null transient (D26).")
    if report.skipped:
        lines.append(f"Not applicable at {report.gate}: {len(report.skipped)} quantities ({', '.join(report.skipped)}).")
    scope = " (primary side, with the secondary side imposed and the walls in their steady limit; D69)" if report.gate == "M1" else ""
    npred = sum(1 for r in report.rows if r.cls in GATED)
    ncal = sum(1 for r in report.rows if r.cls == "C")
    lines.append("")
    if report.failed_quantities:
        lines.append("failed quantities: " + ", ".join(report.failed_quantities))
    if report.failed_parameters:
        lines.append("failed parameters: " + ", ".join(report.failed_parameters))
    for f in report.steady_failures:
        lines.append("failed: " + f)
    if report.quantities_only:
        lines.append(f"QUANTITIES ONLY at {report.gate}: NOT A GATE VERDICT (section 4.4 not evaluated).")
    elif report.passed:
        lines.append(f"GATE {report.gate} PASS{scope}: {npred} class P and G quantities and {ncal} class C targets "
                     "within the D21 rule, every calibrated parameter admissible, section 4.4 shown and met.")
    else:
        if not report.steady_shown:
            lines.append("fail: section 4.4 not shown")
        lines.append(f"GATE {report.gate} FAIL{scope}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", help="results file (JSON, see acceptance.md)")
    ap.add_argument("--gate", choices=GATES, help="gate to evaluate; default: the 'gate' member of the file")
    ap.add_argument("--targets", default=str(DEFAULT_TARGETS), help="target file (default: targets.json beside this script)")
    ap.add_argument("--quiet", action="store_true", help="print only rows that are not passing or informational")
    ap.add_argument("--quantities-only", action="store_true",
                    help="compare quantities and parameters only; not a gate verdict, never exit status 0")
    args = ap.parse_args(argv)
    try:
        targets = Targets.load(args.targets)
        results = Results.load(args.results, targets)
        gate = args.gate or results.gate
        if gate not in GATES:
            raise FormatError("no gate given: use --gate M1|M2 or a 'gate' member in the results file")
        if args.gate and results.gate not in (None, args.gate):
            raise FormatError(f"results file is for gate {results.gate}, --gate says {args.gate}")
        report = Report(targets, results, gate, quantities_only=args.quantities_only)
    except FormatError as e:
        print(f"acceptance.py: {e}", file=sys.stderr)
        return 2
    print(render(report, args.quiet))
    return report.exit_status()


if __name__ == "__main__":
    sys.exit(main())
