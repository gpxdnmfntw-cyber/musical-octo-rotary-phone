#!/usr/bin/env python3
"""Tests of the APR1400 acceptance checker and of its target data (WP-ACC, issue #84; D21, D28).

Run: python3 tests/acc/test_acceptance.py    (standard library only)

1. The target file against steady-state.md: every ID, printed value, SI value, second unit
   system and class of the markdown tables is in targets.json, and the unit conversions
   round-trip to the printed numbers within their printed precision. Every quantity has its
   class from a row of section 4.3 (no default class, D28), every class P, C, G quantity has
   a scale, and the calibrated-parameter registry carries equation_on, admissible interval,
   magnitude and expected sign (D28, T8 R7).
2. The rule of decision D21 on synthetic numbers.
3. Synthetic results files with the evidence of section 4.4 (D28): the reference passes;
   one that fails in each class of section 4.1 fails and names what failed; class I and R
   cannot fail; a class C miss, an inadmissible parameter, a drift above one tenth of a
   tolerance, a short null transient and missing evidence fail.
"""
import copy
import contextlib
import io
import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
VALIDATION = ROOT / "app" / "apr1400" / "validation"
sys.path.insert(0, str(VALIDATION))
import acceptance as acc  # noqa: E402

MD = (VALIDATION / "steady-state.md").read_text(encoding="utf-8")
TARGETS_FILE = acc.Targets.load()
JSON_TEXT = json.loads((VALIDATION / "targets.json").read_text(encoding="utf-8"))

# The level interval of LEVEL_DOWNCOMER is supplied by WP-DATA and is not in targets.json yet
# (D28: no invented values). The synthetic results below need an M2 gate that can pass, so
# they use a copy of the file with TEST-ONLY bounds. These numbers are not data.
_TEST_DATA = copy.deepcopy(JSON_TEXT)
for _p in _TEST_DATA["calibrated_parameters"]:
    if _p["id"] == "LEVEL_DOWNCOMER":
        _p["admissible"].update(lower=0.0, upper=100.0)  # test only
TARGETS = acc.Targets(_TEST_DATA)


def squash(s):
    """Text with spaces and thousands separators removed, for substring comparison."""
    return re.sub(r"[\s,  ]", "", s)


def decimals(s):
    s = s.replace(",", "")
    return len(s.split(".")[1]) if "." in s else 0


def md_rows():
    """Table rows of steady-state.md keyed by their first cell, as squashed text."""
    rows = {}
    for line in MD.splitlines():
        m = re.match(r"\|\s*([A-G]\d+)\s*\|(.*)", line)
        if m:
            rows[m.group(1)] = squash(line)
    return rows


MD_ROWS = md_rows()
MD_SQUASHED = squash(MD)


def base_id(qid):
    return qid.split(".")[0]


# IDs of the target file that steady-state.md does not give an ID row to.
NO_MD_ROW = {"GC1", "GC2", "GC3", "GC4", "GS1", "GS2", "GS3", "GS4", "GS5", "FT1", "FT2", "FT3", "FT4", "A2-A1", "B4-B3"}
# Pressures of the reactor coolant system: the only quantities with the 110 psi scale (D28 decision 4).
RCS_PRESSURES = {"A3", "B1.p", "B2.p", "B3.p", "B4.p", "B5.p", "B6.p", "B7.p", "E1", "B4-B3"}
# Values that steady-state.md prints in a note, not in the table row of the ID.
MD_IN_NOTE = {"B6.Q"}


class TargetFile(unittest.TestCase):
    def test_every_md_id_is_in_the_target_file(self):
        ids = {base_id(q.id) for q in TARGETS.quantities}
        missing = sorted(set(MD_ROWS) - ids)
        self.assertEqual(missing, [], "IDs of steady-state.md missing from targets.json")
        self.assertEqual(len(MD_ROWS), 20 + 7 + 5 + 7 + 7 + 13 + 8)  # A1-A20, B1-B7, C1-C5, D1-D7, E1-E7, F1-F13, G1-G8

    def test_target_ids_that_are_not_md_rows_are_the_documented_ones(self):
        extra = {q.id for q in TARGETS.quantities if base_id(q.id) not in MD_ROWS}
        self.assertEqual(extra, NO_MD_ROW)

    def test_required_fields(self):
        for q in JSON_TEXT["quantities"]:
            for key in ("id", "name", "dcd_printed", "dcd_value", "dcd_unit", "si_value", "si_unit", "print_step", "class", "scale", "source"):
                self.assertIn(key, q, q["id"])
            self.assertEqual(set(q["class"]), {"M1", "M2"})
            for g in acc.GATES:
                self.assertIn(q["class"][g], acc.CLASSES + ("n/a",), q["id"])
            self.assertTrue(q["source"], q["id"])
            for s in q["source"]:
                self.assertEqual(s["accession"], JSON_TEXT["chapters"][s["chapter"]]["accession"])
                self.assertTrue(s["table"].startswith(("Table ", "Figure ")))
                self.assertIn("page", s)
            self.assertIn(q["scale"], ["self", "none"] + list(JSON_TEXT["scales"]))
        self.assertEqual(JSON_TEXT["document"]["id"], "APR1400-K-X-FS-14002-NP")
        self.assertEqual({c["accession"] for c in JSON_TEXT["chapters"].values()},
                         {"ML18228A651", "ML18228A652", "ML18228A657", "ML18228A662"})

    def test_pages_named_in_md_are_in_the_file(self):
        """Every 'p. x.y-z' of steady-state.md that sits in the row or heading of a table is a page of some source."""
        pages = {s["page"] for q in JSON_TEXT["quantities"] for s in q["source"] if s["page"]}
        for needle in ("4.4-30", "4.4-41", "15.6-64", "5.1-6", "10.1-7", "5.1-7", "15.6-70", "4.4-33", "5.4-91", "4.4-34", "5.4-90",
                       "5.4-109", "5.4-136", "15.0-40", "5.1-8", "4.4-31"):
            self.assertIn(needle, pages)
            self.assertIn(needle, MD)

    def test_printed_values_are_in_md(self):
        """dcd_printed, si_printed and the second unit system appear in the row of the ID."""
        for q in JSON_TEXT["quantities"]:
            hay = MD_SQUASHED if (q["id"] in NO_MD_ROW or q["id"] in MD_IN_NOTE) else MD_ROWS[base_id(q["id"])]
            needles = [q["dcd_printed"]]
            if q.get("si_printed"):
                needles.append(q["si_printed"])
            if q.get("dcd_alt"):
                needles.append(q["dcd_alt"]["printed"])
            for n in needles:
                self.assertIn(squash(n), hay, f"{q['id']}: '{n}' not in steady-state.md")

    def test_dcd_value_is_the_printed_number(self):
        for q in JSON_TEXT["quantities"]:
            printed = float(q["dcd_printed"].replace(",", "")) * q["dcd_multiplier"]
            self.assertTrue(math.isclose(printed, q["dcd_value"], rel_tol=1e-12), q["id"])
            if "print_step_note" not in q:
                step = 10.0 ** (-decimals(q["dcd_printed"])) * q["dcd_multiplier"]
                self.assertTrue(math.isclose(step, q["print_step"], rel_tol=1e-12), q["id"])
            else:
                self.assertGreater(q["print_step"], 0)

    def test_si_conversion_is_exact_and_round_trips(self):
        for q in JSON_TEXT["quantities"]:
            si = acc.convert(q["dcd_value"], q["dcd_unit"], q["si_unit"])
            self.assertTrue(math.isclose(si, q["si_value"], rel_tol=1e-12, abs_tol=1e-300), q["id"])
            back = acc.convert(q["si_value"], q["si_unit"], q["dcd_unit"])
            self.assertTrue(math.isclose(back, q["dcd_value"], rel_tol=1e-12, abs_tol=1e-9), q["id"])

    def test_printed_si_column_round_trips_to_the_dcd_value_within_printed_precision(self):
        """The SI number printed in steady-state.md, converted back, agrees with the DCD number.

        Both numbers are rounded, so they agree if their rounding intervals overlap:
        |x_back - x_dcd| <= half step of the DCD value + half step of the SI value, in the DCD unit."""
        n = 0
        for q in JSON_TEXT["quantities"]:
            if not q.get("si_printed"):
                continue
            n += 1
            x = float(q["si_printed"])
            back = acc.convert(x, q["si_unit"], q["dcd_unit"])
            half = 0.5 * q["print_step"] + 0.5 * acc.convert_step(10.0 ** (-decimals(q["si_printed"])), q["si_unit"], q["dcd_unit"])
            self.assertLessEqual(abs(back - q["dcd_value"]), half, f"{q['id']}: {x} {q['si_unit']} -> {back} {q['dcd_unit']}")
        self.assertGreater(n, 60)

    def test_second_unit_system_of_the_dcd_round_trips_within_printed_precision(self):
        n = 0
        off = []
        for q in JSON_TEXT["quantities"]:
            alt = q.get("dcd_alt")
            if not alt:
                continue
            n += 1
            conv = acc.convert(q["dcd_value"], q["dcd_unit"], alt["unit"])
            half = 0.5 * alt["print_step"] + 0.5 * acc.convert_step(q["print_step"], q["dcd_unit"], alt["unit"])
            if abs(conv - alt["value"]) > half:
                off.append(q["id"])
            self.assertTrue(math.isclose(float(alt["printed"].replace(",", "")) * alt["multiplier"], alt["value"], rel_tol=1e-12))
        self.assertGreater(n, 30)
        # F5: the DCD's own 8.975e6 lbm/hr and 4.070e6 kg/hr differ by 0.024 %, more than their printed precision.
        # The list must stay exactly this one; it is recorded in the note of F5 in targets.json.
        self.assertEqual(off, ["F5"])

    def test_derived_quantities(self):
        by = TARGETS.by_id
        for qid in ("B4-B3", "A2-A1"):
            a, b = by[qid].derived_from
            self.assertTrue(math.isclose(by[a].raw["dcd_value"] - by[b].raw["dcd_value"], by[qid].raw["dcd_value"], rel_tol=1e-12), qid)
            self.assertTrue(math.isclose(by[qid].raw["print_step"], by[a].raw["print_step"] + by[b].raw["print_step"], rel_tol=1e-12), qid)

    def test_section_2_1_energy_balance_in_the_data(self):
        """Printed numbers that follow from each other: A9 = 2 A14 = 4 A15, A12 + bypass = A9, C1..C4 sum to C5."""
        v = {q.id: q.raw["dcd_value"] for q in TARGETS.quantities}
        self.assertTrue(math.isclose(v["A9"], 2 * v["A14"], rel_tol=1e-9))
        self.assertTrue(math.isclose(v["A9"], 4 * v["A15"], rel_tol=1e-9))
        self.assertTrue(math.isclose(sum(v[f"C{i}"] for i in range(1, 5)), v["C5"], abs_tol=1e-9))

    def test_every_class_p_c_g_quantity_has_a_scale(self):
        """D28 decision 4: scale 'none' only for class I and R; the checker refuses a file that breaks it."""
        none = sorted(q["id"] for q in JSON_TEXT["quantities"] if q["scale"] == "none")
        self.assertEqual(none, ["F11.p", "F4"])
        for q in JSON_TEXT["quantities"]:
            for g in acc.GATES:
                if q["class"][g] in ("P", "C", "G"):
                    self.assertNotEqual(q["scale"], "none", f"{q['id']} is class {q['class'][g]} at {g} without a scale")
        bad = copy.deepcopy(JSON_TEXT)
        next(q for q in bad["quantities"] if q["id"] == "A5")["scale"] = "none"
        with self.assertRaises(acc.FormatError):
            acc.Targets(bad)

    def test_pump_pressure_scale_only_for_reactor_coolant_system_pressures(self):
        pdp = {q["id"] for q in JSON_TEXT["quantities"] if q["scale"] == "pump_dp"}
        self.assertEqual(pdp, RCS_PRESSURES)
        self.assertIn("reactor-coolant-system", JSON_TEXT["scales"]["pump_dp"]["description"])

    def test_scale_none_prints_the_difference_without_percent(self):
        data = reference_results("M2")
        data["quantities"]["F11.p"] += 0.01  # MPa
        out = acc.render(evaluate(data, "M2"))
        line = next(l for l in out.splitlines() if l.startswith("F11.p"))
        self.assertIn("no scale", line)
        self.assertIn("psia", line)
        self.assertNotIn("%", line)

    def test_tolerances_of_section_4_2(self):
        """'temperatures 0.6 F (0.33 K); process-point pressures 5 psi (34.5 kPa); mass flows 1 %'."""
        by = TARGETS.by_id
        t = by["A5"]
        self.assertAlmostEqual(acc.convert_step(0.6, "degF", "K"), 0.01 * t.scale, places=12)
        self.assertAlmostEqual(0.01 * t.scale, 0.3333, places=4)
        b = by["B2.p"]  # MPa
        self.assertAlmostEqual(b.rounding * 1e3, 34.47, places=2)
        self.assertAlmostEqual(0.01 * b.scale * 1e3 / 6.894757293168, 1.1, places=6)  # 1.1 psi
        self.assertGreater(b.rounding, 0.01 * b.scale)
        self.assertAlmostEqual(by["A9"].scale, by["A9"].ref)
        self.assertAlmostEqual(by["B4-B3"].rounding, 10 * 6.894757293168, places=9)  # 10 psi, in kPa
        self.assertAlmostEqual(by["B4-B3"].scale, 110 * 6.894757293168, places=9)
        self.assertAlmostEqual(by["A5"].rounding, 0.5 * 5.0 / 9.0, places=12)


# D28 decision 3 and T8 section 8.4
REGISTRY = {
    # id: (equation_on, lower, lower_closed, upper, expected sign)
    "K_SG_PRIMARY": ("A9", 0.0, True, None, -1),
    "K_BYPASS": ("A11", 0.0, True, None, -1),
    "K_VESSEL_C1": ("C1", 0.0, True, None, 1),
    "K_VESSEL_C2": ("C2", 0.0, True, None, 1),
    "K_VESSEL_C3": ("C3", 0.0, True, None, 1),
    "K_VESSEL_C4": ("C4", 0.0, True, None, 1),
    "H_SECONDARY": ("A4", 0.0, False, None, -1),
    "R_FOULING": ("A4", 0.0, True, None, 1),
    "LEVEL_DOWNCOMER": ("F7", "WP-DATA", True, "WP-DATA", 1),
}


class ParameterRegistry(unittest.TestCase):
    def test_identifiers_and_fields(self):
        params = {p["id"]: p for p in JSON_TEXT["calibrated_parameters"]}
        self.assertEqual(set(params), set(REGISTRY))
        for pid, (eq, lo, lo_closed, hi, sign) in REGISTRY.items():
            p = params[pid]
            self.assertEqual(p["equation_on"], eq, pid)
            self.assertIn(eq, p["calibrates"], pid)
            adm = p["admissible"]
            self.assertEqual(adm["lower"], lo, pid)
            self.assertIs(adm["lower_closed"], lo_closed, pid)
            self.assertEqual(adm["upper"], hi, pid)
            self.assertIsInstance(adm["upper_closed"], bool, pid)
            self.assertTrue(adm["reason"].strip(), pid)
            self.assertIn("D28", adm["reason"], pid)
            self.assertEqual(p["expected_sign"], sign, pid)
            self.assertTrue(isinstance(p["magnitude"], float) and math.isfinite(p["magnitude"]) and p["magnitude"] > 0, pid)
            self.assertTrue(p["magnitude_basis"].strip(), pid)

    def test_admissible_bounds_are_numbers_or_unbounded(self):
        """A bound is a number or null (unbounded). LEVEL_DOWNCOMER fails until WP-DATA supplies its bounds."""
        for p in JSON_TEXT["calibrated_parameters"]:
            if p["id"] == "LEVEL_DOWNCOMER":
                continue
            for k in ("lower", "upper"):
                v = p["admissible"][k]
                self.assertTrue(v is None or (isinstance(v, float) and math.isfinite(v)), f"{p['id']}.{k}")

    @unittest.expectedFailure
    def test_level_interval_supplied_by_wp_data(self):
        """Known gap (D28, D40): the bottom and top elevation of the model downcomer come from WP-DATA (#79).

        Strict expected failure under ADR 0040 section 2 (decision D40): it records a missing input
        of a named open work package, never a numerical result, and it asserts the final condition.
        It fails, and is marked as an expected failure, until the bounds are in targets.json.
        Once they are, it passes, unittest reports an unexpected success (a failed run), and the
        marker must go, in the change that also makes the magnitude of LEVEL_DOWNCOMER upper - lower.
        The ordinary tests test_m2_cannot_pass_with_the_level_interval_not_supplied and test_targets_file_m2_fails_on_the_level_interval
        show that gate M2 fails without the input. The gate M2 does not close while this marker exists."""
        adm = next(p for p in JSON_TEXT["calibrated_parameters"] if p["id"] == "LEVEL_DOWNCOMER")["admissible"]
        for k in ("lower", "upper"):
            self.assertIsInstance(adm[k], float, k)
        self.assertLess(adm["lower"], adm["upper"])

    def test_m2_cannot_pass_with_the_level_interval_not_supplied(self):
        rep = acc.Report(TARGETS_FILE, acc.Results(reference_results("M2"), TARGETS_FILE), "M2")
        self.assertFalse(rep.passed)
        self.assertEqual(rep.failed_parameters, ["LEVEL_DOWNCOMER"])
        self.assertEqual(rep.failed_quantities, [])
        self.assertIn("INTERVAL NOT SUPPLIED", acc.render(rep))


def expand_md_ids(cell, qty):
    """IDs of a row of the section 4.3 table as target IDs. None for rows not about IDs."""
    qty = qty.lower()
    field = "p" if "pressure" in qty else ("Q" if "volumetric" in qty else "T")
    fields = ["T", "p"] if ("pressure" in qty and "temperature" in qty) else [field]
    q_map = {"pressure": "p", "temperature": "T", "outlet": "out", "inlet": "in"}
    cell = re.sub(r" = .*$", "", cell.replace("−", "-").replace("–", "-"))
    if cell.strip() == "§2.8":
        return ["FT1", "FT2", "FT3", "FT4"]
    if cell.strip() in ("—", "-"):
        if qty.startswith("geometry given with"):  # D28: the geometry of sections 2.1 and 2.6
            return ["GC1", "GC2", "GC3", "GC4", "GS1", "GS2", "GS3", "GS4", "GS5"]
        return []  # a row without a DCD value (reported only); checked in the test
    out = []
    for item in [i.strip() for i in cell.split(",")]:
        if re.fullmatch(r"B4 - B3", item):
            out.append("B4-B3")
            continue
        if re.fullmatch(r"A2 - A1", item):
            out.append("A2-A1")
            continue
        m = re.fullmatch(r"([A-G])(\d+)-(?:[A-G])?(\d+)", item)
        if m:
            for k in range(int(m.group(2)), int(m.group(3)) + 1):
                i = f"{m.group(1)}{k}"
                out += [f"{i}.{f}" for f in fields] if m.group(1) == "B" else [i]
            continue
        m = re.fullmatch(r"B3/B4 \((\w+)\)", item)
        if m:
            out += [f"B3.{q_map[m.group(1)]}", f"B4.{q_map[m.group(1)]}"]
            continue
        m = re.fullmatch(r"([A-G]\d+)(?: \((.*)\))?", item)
        assert m, item
        i, qual = m.groups()
        if qual in q_map:
            out.append(f"{i}.{q_map[qual]}")
        elif qual == "3.0 %":  # 'A11 (3.0 %)': the design maximum
            out.append(i)
        elif qual == "2.4 %":  # 'A11 (2.4 %)': the best estimate
            out.append(f"{i}.be")
        elif qual:
            raise AssertionError(f"unknown qualifier in section 4.3: {item}")
        elif i[0] == "B":
            out += [f"{i}.{f}" for f in fields]
        elif i not in TARGETS.by_id:  # F10, F11, F12, F13: one row of 4.3 covers all parts
            out += [t for t in TARGETS.by_id if t.startswith(i + ".")]
        else:
            out.append(i)
    return out


def md_classification():
    """Rows of the section 4.3 table: list of (quantity text, ids cell, M1, M2)."""
    sec = MD.split("### 4.3 Classification")[1].split("Remarks on the classification")[0]
    rows = []
    for line in sec.splitlines():
        if not line.startswith("|") or line.startswith("|---") or "| Quantity |" in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append((cells[0], cells[1], cells[2], cells[3]))
    return rows


def cls_letter(cell):
    cell = cell.strip()
    if cell.startswith("—") or cell == "-":
        return "n/a"
    return cell.split()[0]


class Classification(unittest.TestCase):
    def test_classes_equal_section_4_3(self):
        """D28 decision 2: every quantity has exactly one class, from a row of section 4.3. No default class.

        The only quantities without a row of their own repeat the printed value of another one
        (same_as in targets.json); they take its class."""
        rows = md_classification()
        self.assertGreater(len(rows), 30)
        covered = {}
        no_ids = []
        for qty, ids, m1, m2 in rows:
            targets = expand_md_ids(ids, qty)
            if not targets:
                no_ids.append(qty)
                self.assertEqual((cls_letter(m1), cls_letter(m2)), ("R", "R"), qty)  # no DCD value: reported only
                continue
            for t in targets:
                self.assertIn(t, TARGETS_FILE.by_id, f"{qty}: {t}")
                self.assertNotIn(t, covered, f"{t} has two rows in section 4.3 ({covered.get(t)}, {qty})")
                q = TARGETS_FILE.by_id[t]
                self.assertEqual(q.klass("M1"), cls_letter(m1), f"{t} at M1 ({qty})")
                self.assertEqual(q.klass("M2"), cls_letter(m2), f"{t} at M2 ({qty})")
                covered[t] = qty
        self.assertEqual(len(no_ids), 1, no_ids)  # 'Steam generator form loss against a handbook estimate; ...'
        aliases = {q["id"]: q["same_as"] for q in JSON_TEXT["quantities"] if "same_as" in q}
        uncovered = {q.id for q in TARGETS_FILE.quantities} - set(covered)
        self.assertEqual(uncovered, set(aliases), "quantities of section 2 without a class in section 4.3")
        self.assertEqual(set(aliases), {"B1.T", "B2.w", "B3.w", "B4.w", "B5.w", "B6.w", "B7.w"})
        for b, a in aliases.items():
            self.assertIn(a, covered, b)
            self.assertEqual(TARGETS_FILE.by_id[b].classes, TARGETS_FILE.by_id[a].classes, b)
            self.assertEqual(TARGETS_FILE.by_id[b].raw["dcd_value"], TARGETS_FILE.by_id[a].raw["dcd_value"], b)

    def test_no_default_class_notes_remain(self):
        for q in JSON_TEXT["quantities"]:
            self.assertNotIn("carried as class R", q.get("note", ""), q["id"])
            self.assertNotIn("Not classified", q.get("note", ""), q["id"])

    def test_classes_of_ruling_d28(self):
        expect = {"A2": ("R", "R"), "A11.be": ("R", "R"), "D1": ("I", "I"), "D2": ("I", "I"), "D5": ("I", "I"),
                  "D6": ("I", "I"), "E3": ("n/a", "R"), "E7.lo": ("n/a", "R"), "E7.hi": ("n/a", "R")}
        expect.update({f"GC{i}": ("I", "I") for i in range(1, 5)})
        expect.update({f"GS{i}": ("I", "I") for i in range(1, 6)})
        expect.update({f"FT{i}": ("R", "R") for i in range(1, 5)})
        for qid, (m1, m2) in expect.items():
            self.assertEqual(TARGETS_FILE.by_id[qid].classes, {"M1": m1, "M2": m2}, qid)

    def test_one_calibrated_parameter_per_calibrated_target(self):
        """Section 4.1: the number of calibrated parameters equals the number of class C targets."""
        for gate in acc.GATES:
            c_ids = {q.id for q in TARGETS.quantities if q.klass(gate) == "C"}
            params = TARGETS.parameters_at(gate)
            seen = []
            for p in params:
                for qid in p["calibrates"]:
                    self.assertEqual(TARGETS.by_id[qid].klass(gate), "C", f"{p['id']} calibrates {qid}")
                    seen.append(qid)
            self.assertEqual(sorted(seen), sorted(c_ids), gate)  # each C quantity by exactly one parameter
            groups = {tuple(p["calibrates"]) for p in params}
            self.assertEqual(len(groups), len(params))
        self.assertEqual(len(TARGETS.parameters_at("M1")), 7)
        self.assertEqual(len(TARGETS.parameters_at("M2")), 8)


class Rule(unittest.TestCase):
    def test_rule_branches(self):
        ref, s, r = 100.0, 100.0, 0.0
        self.assertTrue(acc.passes(100.99, ref, s, r))  # 0.99 % of the scale
        self.assertFalse(acc.passes(101.01, ref, s, r))  # 1.01 %
        self.assertFalse(acc.passes(101.0, ref, s, r))  # exactly 1 %: the rule says below
        self.assertTrue(acc.passes(99.001, ref, s, r))
        self.assertFalse(acc.passes(98.99, ref, s, r))
        # rounding branch: outside 1 % of the scale, inside the half step
        self.assertTrue(acc.passes(105.0, ref, 100.0, 5.0))
        self.assertFalse(acc.passes(105.1, ref, 100.0, 5.0))
        self.assertTrue(acc.passes(95.0, ref, 100.0, 5.0))
        self.assertFalse(acc.passes(math.nan, ref, s, r))
        self.assertFalse(acc.passes(math.inf, ref, s, r))


def reference_evidence(gate):
    """Section 4.4 evidence as the driver writes it (D28 decision 5); passes at the gate."""
    times = {"loop_transit": 15.0, "fuel_rod": 6.0}
    if gate == "M2":
        times["sg_secondary_residence"] = 87.0
    return {"certificate": {"status": "certified", "repeated_solves": 1, "max_scaled_residual": 0.25},
            "null_transient": {"duration": 10.0 * max(times.values()), "reference_times": times,
                               "slab_size": 0.012, "time_degree": 1, "max_visible_growth_rate": 6.0 / 0.012,
                               "slabs": 72500, "initial_guess_returns": 72500,
                               "drift": {q.id: 0.0 for q in TARGETS.active(gate) if q.klass(gate) in ("P", "C")}}}


def reference_results(gate):
    return {"gate": gate,
            "quantities": {q.id: q.ref for q in TARGETS.active(gate) if not q.derived_from},
            "calibrated": {p["id"]: {"value": 1.0, "admissible": True} for p in TARGETS.parameters_at(gate)},
            "steady_state": reference_evidence(gate)}


def evaluate(data, gate, **kw):
    return acc.Report(TARGETS, acc.Results(json.loads(json.dumps(data)), TARGETS), gate, **kw)


def tolerance_of(q):
    return acc.tolerance(q)


class SyntheticResults(unittest.TestCase):
    def test_reference_passes_at_both_gates(self):
        for gate in acc.GATES:
            rep = evaluate(reference_results(gate), gate)
            self.assertTrue(rep.passed, gate)
            self.assertEqual(rep.failed_quantities, [])
            gated = [r for r in rep.rows if r.cls in acc.GATED]
            self.assertGreater(len(gated), 30)
            self.assertTrue(all(r.status == "PASS" and r.err < 1e-12 for r in gated))
            self.assertTrue(all(r.status == "calib. met" for r in rep.rows if r.cls == "C"))
            self.assertEqual(rep.steady_failures, [])

    def test_class_p_off_fails_and_names_the_quantity_at_both_gates(self):
        n = 0
        for gate in acc.GATES:
            for q in TARGETS.active(gate):
                if q.klass(gate) != "P" or q.derived_from:
                    continue
                n += 1
                for sign in (1.0, -1.0):
                    data = reference_results(gate)
                    data["quantities"][q.id] = q.ref + sign * 1.5 * tolerance_of(q)  # outside the 1 % and outside the rounding
                    rep = evaluate(data, gate)
                    self.assertFalse(rep.passed, f"{gate} {q.id}")
                    self.assertIn(q.id, rep.failed_quantities)
                    if q.id not in ("B4.p", "B3.p"):  # these two also move the pump pressure rise
                        self.assertEqual(rep.failed_quantities, [q.id], f"{gate} {q.id}")
                data = reference_results(gate)
                data["quantities"][q.id] = q.ref + 0.9 * tolerance_of(q)  # inside
                self.assertTrue(evaluate(data, gate).passed, f"{gate} {q.id} inside")
        self.assertGreater(n, 60)

    def test_one_class_p_quantity_off_by_1_5_percent_of_its_scale(self):
        """The acceptance example of issue #84, with a quantity whose rounding is below 1 % of its scale."""
        q = TARGETS.by_id["A5"]  # hot leg temperature
        self.assertLess(q.rounding, 0.01 * q.scale)
        data = reference_results("M1")
        data["quantities"]["A5"] = q.ref + 0.015 * q.scale
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rep = evaluate(data, "M1")
        self.assertFalse(rep.passed)
        self.assertEqual(rep.failed_quantities, ["A5"])
        self.assertIn("GATE M1 FAIL", acc.render(rep))
        self.assertRegex(acc.render(rep), r"A5 +P .*FAIL")

    def test_pump_pressure_rise_is_formed_from_the_two_pressures(self):
        """B4 - B3 is formed by the checker; it is class R by D23, so it is reported and never decides."""
        data = reference_results("M2")
        data["quantities"]["B4.p"] += 0.9 * TARGETS.by_id["B4.p"].rounding  # inside each pressure's rounding
        self.assertTrue(evaluate(data, "M2").passed)
        dp, b4 = TARGETS.by_id["B4-B3"], TARGETS.by_id["B4.p"]
        data["quantities"]["B4.p"] = b4.ref + acc.convert_step(1.5 * dp.rounding, dp.si_unit, b4.si_unit)
        rep = evaluate(data, "M2")
        self.assertEqual(rep.failed_quantities, ["B4.p"])
        row = next(r for r in rep.rows if r.q.id == "B4-B3")
        self.assertEqual(row.status, "reported")
        self.assertAlmostEqual(row.diff, 1.5 * TARGETS.by_id["B4-B3"].rounding, places=9)

    def test_class_g_off_fails(self):
        for gate in acc.GATES:
            for q in TARGETS.active(gate):
                if q.klass(gate) != "G":
                    continue
                data = reference_results(gate)
                data["quantities"][q.id] = q.ref + 1.5 * tolerance_of(q)
                rep = evaluate(data, gate)
                self.assertEqual(rep.failed_quantities, [q.id])

    def test_missing_class_p_or_g_quantity_fails(self):
        for qid, gate in (("A5", "M1"), ("G1", "M2"), ("F1", "M2")):
            data = reference_results(gate)
            del data["quantities"][qid]
            rep = evaluate(data, gate)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.failed_quantities, [qid])
            self.assertEqual([r.status for r in rep.rows if r.q.id == qid], ["MISSING"])

    def test_class_c_inadmissible_parameter_fails_the_gate(self):
        for gate in acc.GATES:
            for p in TARGETS.parameters_at(gate):
                data = reference_results(gate)
                data["calibrated"][p["id"]] = {"value": -0.1, "admissible": True}  # below every lower bound
                rep = evaluate(data, gate)
                self.assertFalse(rep.passed)
                self.assertEqual(rep.failed_parameters, [p["id"]])
                data["calibrated"][p["id"]] = {"value": 2.0, "admissible": False}  # flagged by the driver
                self.assertEqual(evaluate(data, gate).failed_parameters, [p["id"]])
                data["calibrated"][p["id"]] = 3.0  # a bare number inside the interval is admissible
                self.assertTrue(evaluate(data, gate).passed)
                for bad in (float("nan"), float("inf")):
                    data["calibrated"][p["id"]] = bad
                    self.assertEqual(evaluate(data, gate).failed_parameters, [p["id"]])
                del data["calibrated"][p["id"]]
                self.assertEqual(evaluate(data, gate).failed_parameters, [p["id"]])
        # a zero loss coefficient or fouling resistance is inside its closed interval
        data = reference_results("M1")
        data["calibrated"]["K_BYPASS"] = 0.0
        self.assertTrue(evaluate(data, "M1").passed)
        data = reference_results("M2")
        data["calibrated"]["R_FOULING"] = 0.0
        self.assertTrue(evaluate(data, "M2").passed)

    def test_zero_secondary_heat_transfer_coefficient_is_outside_its_interval(self):
        """D28 decision 3: h > 0. 'Finite and not negative' would accept h = 0; the interval does not."""
        data = reference_results("M1")
        data["calibrated"]["H_SECONDARY"] = {"value": 0.0, "admissible": True}  # the driver's true does not override
        rep = evaluate(data, "M1")
        self.assertFalse(rep.passed)
        self.assertEqual(rep.failed_parameters, ["H_SECONDARY"])
        self.assertIn("INADMISSIBLE", acc.render(rep))
        data["calibrated"]["H_SECONDARY"] = 5e-324  # the smallest positive double is inside (0, inf)
        self.assertTrue(evaluate(data, "M1").passed)

    def test_level_outside_its_interval_fails(self):
        for v in (-1.0, 100.5):  # outside the TEST-ONLY interval [0, 100]
            data = reference_results("M2")
            data["calibrated"]["LEVEL_DOWNCOMER"] = v
            self.assertEqual(evaluate(data, "M2").failed_parameters, ["LEVEL_DOWNCOMER"], v)
        for v in (0.0, 100.0):  # closed ends
            data["calibrated"]["LEVEL_DOWNCOMER"] = v
            self.assertTrue(evaluate(data, "M2").passed, v)

    def test_parameters_of_the_other_gate_are_not_required(self):
        data = reference_results("M1")
        self.assertNotIn("R_FOULING", data["calibrated"])
        self.assertTrue(evaluate(data, "M1").passed)
        data = reference_results("M2")
        self.assertNotIn("H_SECONDARY", data["calibrated"])
        self.assertTrue(evaluate(data, "M2").passed)

    def test_class_c_miss_fails_the_gate(self):
        """D28 decision 1: a class C target is an equation of the solved system; a miss fails."""
        n = 0
        for gate in acc.GATES:
            for q in TARGETS.active(gate):
                if q.klass(gate) != "C":
                    continue
                n += 1
                data = reference_results(gate)
                data["quantities"][q.id] = q.ref + 1.5 * tolerance_of(q)
                rep = evaluate(data, gate)
                self.assertFalse(rep.passed, f"{gate} {q.id}")
                self.assertEqual(rep.failed_quantities, [q.id])
                self.assertEqual([r.status for r in rep.rows if r.q.id == q.id], ["calib. off"])
                self.assertIn("GATE %s FAIL" % gate, acc.render(rep))
                data["quantities"][q.id] = q.ref + 0.9 * tolerance_of(q)
                self.assertTrue(evaluate(data, gate).passed, f"{gate} {q.id} inside")
                del data["quantities"][q.id]
                rep = evaluate(data, gate)
                self.assertEqual(rep.failed_quantities, [q.id])
                self.assertEqual([r.status for r in rep.rows if r.q.id == q.id], ["MISSING"])
        self.assertGreaterEqual(n, 2 * 11)

    def test_class_i_and_r_never_affect_the_verdict(self):
        for gate in acc.GATES:
            data = reference_results(gate)
            n = 0
            for q in TARGETS.active(gate):
                if q.klass(gate) in ("I", "R") and not q.derived_from:
                    data["quantities"][q.id] = q.ref * 7.0 + 1.0e3
                    n += 1
            self.assertGreater(n, 20)
            rep = evaluate(data, gate)
            self.assertTrue(rep.passed)
            for r in rep.rows:
                if r.cls == "R":
                    self.assertEqual(r.status, "reported")
                    self.assertIsNotNone(r.diff)
            data["quantities"].update({q.id: float("nan") for q in TARGETS.active(gate) if q.klass(gate) == "R" and not q.derived_from})
            self.assertTrue(evaluate(data, gate).passed)

    def test_not_applicable_quantities_are_skipped(self):
        rep = evaluate(reference_results("M1"), "M1")
        ids = {r.q.id for r in rep.rows}
        for qid in ("F7", "F8", "F9", "E2", "E4", "F6", "F10.dc", "B1.T"):
            self.assertNotIn(qid, ids)
            self.assertIn(qid, rep.skipped)
        self.assertEqual(TARGETS.by_id["F5"].klass("M1"), "R")
        self.assertEqual(TARGETS.by_id["F5"].klass("M2"), "P")

    def test_missing_steady_state_fails_the_gate(self):
        """D28 decision 5: a gate verdict needs section 4.4; without the evidence it is a fail."""
        for gate in acc.GATES:
            data = reference_results(gate)
            del data["steady_state"]
            rep = evaluate(data, gate)
            self.assertFalse(rep.passed)
            self.assertEqual((rep.failed_quantities, rep.failed_parameters), ([], []))
            self.assertIn("fail: section 4.4 not shown", acc.render(rep))
            for part in ("certificate", "null_transient"):
                data = reference_results(gate)
                del data["steady_state"][part]
                rep = evaluate(data, gate)
                self.assertFalse(rep.passed, part)
                self.assertIn("not shown", acc.render(rep), part)

    def test_certificate_status_decides_item_1(self):
        for status in ("not_certified", "stalled"):
            data = reference_results("M2")
            data["steady_state"]["certificate"]["status"] = status
            rep = evaluate(data, "M2")
            self.assertFalse(rep.passed, status)
            self.assertEqual(rep.steady_failures, [f"4.4 item 1: certificate status {status}"])

    def test_null_max_scaled_residual_is_not_available_not_a_format_error(self):
        """D48 (ADR 0048 decision 3, #146 N1): null is accepted and printed n/a; item 1 decides by the status."""
        for gate in acc.GATES:
            data = reference_results(gate)
            data["steady_state"]["certificate"]["max_scaled_residual"] = None
            rep = evaluate(data, gate)  # no FormatError
            self.assertFalse(rep.passed, gate)
            self.assertEqual(len(rep.steady_failures), 1)
            self.assertIn("4.4 item 1", rep.steady_failures[0])
            self.assertIn("max_scaled_residual not available", rep.steady_failures[0])
            self.assertIn("max |F_i|/(gamma_n T_i) n/a", acc.render(rep))
            data["steady_state"]["certificate"]["status"] = "not_certified"  # the writer's file for a failed run
            rep = evaluate(data, gate)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.steady_failures, ["4.4 item 1: certificate status not_certified"])

    def test_drift_above_one_tenth_of_a_tolerance_fails(self):
        for gate, qid in (("M1", "A5"), ("M2", "F1"), ("M2", "A9")):  # class P and class C quantities
            q = TARGETS.by_id[qid]
            for sign in (1.0, -1.0):
                data = reference_results(gate)
                data["steady_state"]["null_transient"]["drift"][qid] = sign * 1.01 * 0.1 * tolerance_of(q)
                rep = evaluate(data, gate)
                self.assertFalse(rep.passed, qid)
                self.assertEqual(len(rep.steady_failures), 1)
                self.assertIn(f"drift of {qid}", rep.steady_failures[0])
            data["steady_state"]["null_transient"]["drift"][qid] = 0.1 * tolerance_of(q)  # exactly one tenth passes
            self.assertTrue(evaluate(data, gate).passed, qid)
            del data["steady_state"]["null_transient"]["drift"][qid]
            rep = evaluate(data, gate)
            self.assertEqual(rep.steady_failures, [f"4.4 item 2: drift of {qid} not shown"])

    def test_short_null_transient_fails(self):
        for gate, longest in (("M1", "loop_transit"), ("M2", "sg_secondary_residence")):
            data = reference_results(gate)
            n = data["steady_state"]["null_transient"]
            n["duration"] = 10.0 * n["reference_times"][longest] * (1 - 1e-12)
            rep = evaluate(data, gate)
            self.assertFalse(rep.passed, gate)
            self.assertEqual(len(rep.steady_failures), 1)
            self.assertIn("duration", rep.steady_failures[0])
            n["reference_times"]["fuel_rod"] = 200.0  # the longest time decides
            n["duration"] = 1999.0
            self.assertFalse(evaluate(data, gate).passed)
            n["duration"] = 2000.0
            self.assertTrue(evaluate(data, gate).passed)
        data = reference_results("M2")
        del data["steady_state"]["null_transient"]["reference_times"]["sg_secondary_residence"]
        rep = evaluate(data, "M2")
        self.assertIn("4.4 item 2: reference time 'sg_secondary_residence' not shown", rep.steady_failures)

    def test_evidence_is_printed(self):
        out = acc.render(evaluate(reference_results("M2"), "M2"))
        for s in ("certificate certified", "repeated solves 1", "slab size", "N_t 1", "largest visible growth rate",
                  "initial-guess returns", "required 870 s", "not tested by the null transient"):
            self.assertIn(s, out)

    def test_quantities_only_is_not_a_gate_verdict(self):
        data = reference_results("M2")
        del data["steady_state"]
        rep = evaluate(data, "M2", quantities_only=True)
        self.assertFalse(rep.passed)
        self.assertEqual(rep.exit_status(), acc.EXIT_QUANTITIES_ONLY)
        self.assertNotEqual(rep.exit_status(), 0)
        out = acc.render(rep)
        self.assertIn("NOT A GATE VERDICT", out)
        self.assertNotIn("PASS", out.splitlines()[-1])
        data["quantities"]["A5"] += 1.0
        self.assertEqual(evaluate(data, "M2", quantities_only=True).exit_status(), 1)

    def test_m1_verdict_is_worded_as_primary_side(self):
        self.assertIn("primary side, with the secondary side imposed", acc.render(evaluate(reference_results("M1"), "M1")))
        self.assertNotIn("secondary side imposed", acc.render(evaluate(reference_results("M2"), "M2")))

    def test_malformed_results_are_rejected(self):
        bad = [{}, {"quantities": {"Z9": 1.0}}, {"quantities": {"A5": "hot"}}, {"quantities": {"A5": True}},
               {"quantities": {"B4-B3": 1.0}}, {"quantities": {}, "calibrated": {"K_NOPE": 1.0}},
               {"quantities": {}, "calibrated": {"K_BYPASS": {"value": 1.0, "admissible": "yes"}}},
               {"quantities": {}, "steady_state": {"residual_root": True}},
               {"quantities": {}, "steady_state": {"residual_root": True, "null_transient": True}},  # booleans are not evidence
               {"quantities": {}, "steady_state": {"null_transient": True}},
               {"quantities": {}, "steady_state": []}]
        ev = reference_evidence("M2")
        for mutate in (lambda e: e["certificate"].update(status="ok"),
                       lambda e: e["certificate"].pop("repeated_solves"),
                       lambda e: e["certificate"].update(repeated_solves=1.5),
                       lambda e: e["null_transient"].update(duration="long"),
                       lambda e: e["null_transient"].update(time_degree=-1),
                       lambda e: e["null_transient"].pop("slab_size"),
                       lambda e: e["null_transient"]["drift"].update(Z9=0.0),
                       lambda e: e["null_transient"].update(reference_times=[15.0]),
                       lambda e: e.update(extra=1)):
            e = copy.deepcopy(ev)
            mutate(e)
            bad.append({"quantities": {}, "steady_state": e})
        for d in bad:
            with self.assertRaises(acc.FormatError, msg=str(d)):
                acc.Results(d, TARGETS)


class CommandLine(unittest.TestCase):
    def run_cli(self, data, *extra, raw=None):
        """Runs the checker; with the TEST-ONLY level interval unless --targets is given."""
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "results.json"
            f.write_text(raw if raw is not None else json.dumps(data), encoding="utf-8")
            if "--targets" not in extra:
                t = pathlib.Path(d) / "targets-test.json"
                t.write_text(json.dumps(_TEST_DATA), encoding="utf-8")
                extra = (*extra, "--targets", str(t))
            return subprocess.run([sys.executable, "-I", str(VALIDATION / "acceptance.py"), str(f), *extra],
                                  capture_output=True, text=True)

    def test_exit_status_and_table(self):
        r = self.run_cli(reference_results("M2"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("GATE M2 PASS", r.stdout)
        for col in ("ID", "cls", "value", "reference", "error", "tol", "status"):
            self.assertIn(col, r.stdout.splitlines()[0])
        data = reference_results("M2")
        data["quantities"]["A5"] += 1.0
        r = self.run_cli(data)
        self.assertEqual(r.returncode, 1)
        self.assertIn("failed quantities: A5", r.stdout)
        self.assertIn("GATE M2 FAIL", r.stdout)
        data = reference_results("M2")
        data["calibrated"]["K_BYPASS"] = -1.0
        r = self.run_cli(data)
        self.assertEqual(r.returncode, 1)
        self.assertIn("failed parameters: K_BYPASS", r.stdout)

    def test_targets_file_m2_fails_on_the_level_interval(self):
        """With the real targets.json, M2 fails until WP-DATA supplies the level interval (D28)."""
        r = self.run_cli(reference_results("M2"), "--targets", str(VALIDATION / "targets.json"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("failed parameters: LEVEL_DOWNCOMER", r.stdout)
        self.assertIn("INTERVAL NOT SUPPLIED", r.stdout)

    def test_null_max_scaled_residual_is_exit_1_not_2(self):
        """D48 (ADR 0048 decision 3, #146 N1): null is not available; the gate item fails, not the format."""
        data = reference_results("M1")
        data["steady_state"]["certificate"]["max_scaled_residual"] = None
        r = self.run_cli(data, "--gate", "M1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("GATE M1 FAIL", r.stdout)
        data["steady_state"]["certificate"]["max_scaled_residual"] = "n/a"  # a string is still a format error
        self.assertEqual(self.run_cli(data, "--gate", "M1").returncode, 2)

    def test_missing_evidence_is_exit_1(self):
        data = reference_results("M1")
        del data["steady_state"]
        r = self.run_cli(data, "--gate", "M1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("fail: section 4.4 not shown", r.stdout)
        self.assertIn("GATE M1 FAIL", r.stdout)
        data["steady_state"] = {"residual_root": True, "null_transient": True}
        r = self.run_cli(data, "--gate", "M1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("booleans are not evidence", r.stderr)

    def test_quantities_only_never_returns_a_passed_gate(self):
        data = reference_results("M1")
        del data["steady_state"]
        r = self.run_cli(data, "--gate", "M1", "--quantities-only")
        self.assertEqual(r.returncode, acc.EXIT_QUANTITIES_ONLY, r.stdout + r.stderr)
        self.assertIn("NOT A GATE VERDICT", r.stdout)
        self.assertNotIn("GATE M1 PASS", r.stdout)
        data["quantities"]["A5"] += 1.0
        self.assertEqual(self.run_cli(data, "--gate", "M1", "--quantities-only").returncode, 1)

    def test_gate_selection(self):
        data = reference_results("M1")
        del data["gate"]
        self.assertEqual(self.run_cli(data).returncode, 2)  # no gate
        self.assertEqual(self.run_cli(data, "--gate", "M1").returncode, 0)
        self.assertEqual(self.run_cli(reference_results("M1"), "--gate", "M2").returncode, 2)  # contradiction
        r = self.run_cli(reference_results("M1"), "--quiet")
        self.assertEqual(r.returncode, 0)
        self.assertNotIn("A5 ", r.stdout.split("Calibrated")[0].split("\n", 2)[2])

    def test_unreadable_input_is_status_2(self):
        self.assertEqual(self.run_cli(None, raw="not json").returncode, 2)
        self.assertEqual(self.run_cli({"quantities": {"nope": 1}}).returncode, 2)
        r = subprocess.run([sys.executable, "-I", str(VALIDATION / "acceptance.py"), "/nonexistent.json", "--gate", "M1"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main(verbosity=1)
