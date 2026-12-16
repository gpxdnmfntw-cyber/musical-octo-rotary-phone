#!/usr/bin/env python3
"""Acceptance checker for the APR1400 DCD steady state (WP-ACC, decision D21).

Reads a results file of model values keyed by target ID, applies the metric of
steady-state.md section 4 to the targets in targets.json, prints one line per quantity
and the gate verdict (M1 or M2, section 4.5), and exits nonzero if the gate fails.

The only tolerance is the D21 rule. A class P or G quantity passes if
    |x - x_ref| / s < 0.01     or     |x - x_ref| <= r,
with s the scale of the quantity (section 4.2) and r half the last printed digit of the
reference value in the reference unit. No other threshold exists in this file.

Usage:
    python3 acceptance.py RESULTS.json --gate M1|M2 [--targets targets.json] [--quiet]
Exit status: 0 gate passes, 1 gate fails, 2 unreadable or malformed input.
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
RULE_FRACTION = 0.01  # D21: error below 1 % of the scale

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
        kind = raw["scale"]
        if kind == "self":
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
        steady = data.get("steady_state")
        self.steady = None
        if steady is not None:
            keys = ("residual_root", "null_transient")
            if not isinstance(steady, dict) or any(not isinstance(steady.get(k), bool) for k in keys):
                raise FormatError("steady_state must hold boolean residual_root and null_transient")
            self.steady = {k: steady[k] for k in keys}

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


# --------------------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------------------
def passes(x, ref, scale, rounding):
    """D21: error below 1 % of the scale, or within the rounding of the printed value."""
    d = abs(x - ref)
    return d / scale < RULE_FRACTION or d <= rounding


class Row:
    def __init__(self, q, cls, x):
        self.q, self.cls, self.x = q, cls, x
        self.ref, self.scale, self.rounding = q.ref, q.scale, q.rounding
        self.diff = None if x is None else x - q.ref
        self.err = None if x is None else abs(x - q.ref) / q.scale
        self.tol = max(RULE_FRACTION * q.scale, q.rounding)
        self.within = None if x is None else passes(x, q.ref, q.scale, q.rounding)
        if cls in GATED:
            self.status = "MISSING" if x is None else ("PASS" if self.within else "FAIL")
        elif cls == "C":
            self.status = "-" if x is None else ("calib. met" if self.within else "calib. off")
        elif cls == "I":
            self.status = "input"
        else:
            self.status = "reported"
        self.fails = cls in GATED and self.status != "PASS"


def parameter_state(p, entry):
    """'ok', 'MISSING' or 'INADMISSIBLE'. Not negative and finite (D21), or flagged by the driver."""
    if entry is None:
        return "MISSING"
    value, flag = entry
    if flag is False or not math.isfinite(value) or value < 0.0:
        return "INADMISSIBLE"
    return "ok"


class Report:
    def __init__(self, targets, results, gate):
        self.gate = gate
        self.rows = [Row(q, q.klass(gate), results.value(q)) for q in targets.active(gate)]
        self.skipped = [q.id for q in targets.quantities if q.klass(gate) not in CLASSES]
        self.params = [(p, results.parameters.get(p["id"]), parameter_state(p, results.parameters.get(p["id"])))
                       for p in targets.parameters_at(gate)]
        self.steady = results.steady
        self.failed_quantities = [r.q.id for r in self.rows if r.fails]
        self.failed_parameters = [p["id"] for p, _, s in self.params if s != "ok"]
        self.steady_failed = self.steady is not None and not all(self.steady.values())
        self.passed = not (self.failed_quantities or self.failed_parameters or self.steady_failed)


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
        if quiet and r.status in ("PASS", "input", "reported", "-", "calib. met"):
            continue
        table.append((r.q.id, r.cls, r.q.name[:44], r.q.si_unit, _fmt(r.x), _fmt(r.ref),
                      _fmt(r.diff), "-" if r.err is None else f"{100 * r.err:.3f} %",
                      _fmt(r.tol) if r.cls in GATED or r.cls == "C" else "-", r.status))
    widths = [max(len(row[i]) for row in table) for i in range(len(hdr))]
    for k, row in enumerate(table):
        lines.append("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
        if k == 0:
            lines.append("  ".join("-" * w for w in widths))
    lines.append("")
    lines.append(f"Calibrated parameters at {report.gate} (admissible: finite and not negative)")
    idw = max(len(p["id"]) for p, _, _ in report.params)
    namew = max(len(p["name"]) for p, _, _ in report.params)
    for p, entry, state in report.params:
        v = "-" if entry is None else _fmt(entry[0])
        lines.append(f"  {p['id']:<{idw}} {p['name']:<{namew}} {v:>10} {p['unit']:<8} {state}")
    lines.append("")
    if report.steady is None:
        lines.append("Steadiness (section 4.4): not reported in the results file; not evaluated by this checker.")
    else:
        lines.append("Steadiness (section 4.4): residual root %s, null transient %s." % (
            "yes" if report.steady["residual_root"] else "NO", "yes" if report.steady["null_transient"] else "NO"))
    if report.skipped:
        lines.append(f"Not applicable at {report.gate}: {len(report.skipped)} quantities ({', '.join(report.skipped)}).")
    scope = " (primary side, with the secondary side imposed)" if report.gate == "M1" else ""
    npred = sum(1 for r in report.rows if r.cls in GATED)
    lines.append("")
    if report.passed:
        lines.append(f"GATE {report.gate} PASS{scope}: {npred} class P and G quantities within the D21 rule, "
                     "every calibrated parameter admissible.")
    else:
        if report.failed_quantities:
            lines.append("failed quantities: " + ", ".join(report.failed_quantities))
        if report.failed_parameters:
            lines.append("failed parameters: " + ", ".join(report.failed_parameters))
        if report.steady_failed:
            lines.append("failed: steadiness (section 4.4)")
        lines.append(f"GATE {report.gate} FAIL{scope}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", help="results file (JSON, see acceptance.md)")
    ap.add_argument("--gate", choices=GATES, help="gate to evaluate; default: the 'gate' member of the file")
    ap.add_argument("--targets", default=str(DEFAULT_TARGETS), help="target file (default: targets.json beside this script)")
    ap.add_argument("--quiet", action="store_true", help="print only rows that are not passing or informational")
    args = ap.parse_args(argv)
    try:
        targets = Targets.load(args.targets)
        results = Results.load(args.results, targets)
        gate = args.gate or results.gate
        if gate not in GATES:
            raise FormatError("no gate given: use --gate M1|M2 or a 'gate' member in the results file")
        if args.gate and results.gate not in (None, args.gate):
            raise FormatError(f"results file is for gate {results.gate}, --gate says {args.gate}")
        report = Report(targets, results, gate)
    except FormatError as e:
        print(f"acceptance.py: {e}", file=sys.stderr)
        return 2
    print(render(report, args.quiet))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
