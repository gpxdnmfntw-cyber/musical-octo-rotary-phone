# Acceptance checker for the APR1400 DCD steady state

Implements the metric of [steady-state.md](steady-state.md) section 4 (decision D21, ADR 0021) as a program, so that the gates M1 and M2 of [docs/roadmap-dcd-steady.md](../../../docs/roadmap-dcd-steady.md) are evaluated by a program and not by hand. Work package WP-ACC, issue #84. Python, standard library only.

| File | Content |
|---|---|
| `targets.json` | Every quantity of steady-state.md section 2 in machine-readable form |
| `acceptance.py` | The checker: reads a results file, applies the rule per class, prints a table and the gate verdict |
| `consistency.py` | The consistency checks of steady-state.md section 3, recomputed with the repository's IF97 reference (`if97_eval`) |
| `tests/acc/` | Tests: target file against steady-state.md, unit round trips, the rule, synthetic results, section 3 |

## Usage

```
python3 app/apr1400/validation/acceptance.py RESULTS.json --gate M1|M2 [--quiet]
python3 app/apr1400/validation/consistency.py build/src/eos/if97_eval
```

Exit status of `acceptance.py`: 0 the gate passes, 1 it fails, 2 a file is unreadable or malformed. `consistency.py` exits 0 if every number of steady-state.md section 3 is reproduced at its printed precision.

## The rule

Only the rule of D21 is applied, with no other threshold. For a quantity with model value x, reference x_ref (SI), scale s and rounding r:

- pass if |x - x_ref| / s < 0.01, or |x - x_ref| <= r;
- s is |x_ref| for ratio quantities, the 60 F core temperature rise for any temperature, the 110 psi pump pressure rise for any absolute pressure (`scales` in `targets.json`);
- r is half the last printed digit of the DCD value in the reference unit (`print_step`), converted to SI.

The gate verdict is the claim of section 4.5: every class P and class G quantity passes, every class C parameter is admissible and present, and, if the results file reports it, section 4.4 holds. Class I is not compared, class R is printed with its difference and never affects the verdict. A class C quantity is printed with the same comparison (`calib. met` or `calib. off`) and does not decide; the parameter that calibrates it does. A class P or G quantity missing from the results file fails. A quantity marked `n/a` at the gate is not printed. Quantities are keyed by the IDs of steady-state.md section 2 (`B2.p`, `F2.out` for a quantity with several values in one row; `B4-B3` and `A2-A1` for the two differences, formed by the checker from their operands).

## Target file

`targets.json`: `quantities`, one object each, with `id`, `name`, `dcd_printed` (as printed), `dcd_value` and `dcd_unit`, `si_value` and `si_unit` (exact conversion, units in `acceptance.py`), `si_printed` (the SI number of steady-state.md), `dcd_alt` (the DCD's second unit system), `print_step`, `class` (`M1` and `M2`: `I`, `C`, `P`, `G`, `R` or `n/a`), `scale`, `source` (a list of chapter, ADAMS accession, table, page; a page of `null` means steady-state.md names the table without a page), and notes. `calibrated_parameters` lists the free parameters of section 4.3 with the gates they act at and the targets they calibrate. `tests/acc/test_acceptance.py` checks the file against the tables of steady-state.md (IDs, printed numbers, SI numbers, classes), so the two cannot drift, and checks that the conversions reproduce the printed numbers within their printed precision.

IDs of the geometry lists (`GC1`-`GC4`, `GS1`-`GS5`, class I) and of the fuel temperatures of section 2.8 (`FT1`-`FT4`, class R) are assigned in `targets.json`; steady-state.md gives no ID to them. Quantities that section 4.3 does not mention are carried as class R (`note` in the file) until a recorded decision classifies them.

## Results file

JSON, written by the steady-state driver (WP-SS, WP-S1, WP-S2). Values are in the `si_unit` of each quantity in `targets.json`.

```json
{
  "gate": "M1",
  "quantities": {"A1": 3983.0, "A5": 597.04, "B2.p": 15.444, "G1": 164.48},
  "calibrated": {"K_BYPASS": {"value": 12.3, "admissible": true}, "K_VESSEL_C1": 4.1},
  "steady_state": {"residual_root": true, "null_transient": true}
}
```

- `gate` is optional if `--gate` is given; the two must agree.
- `quantities`: ID to value. An ID that is not in `targets.json`, or is a derived one, is an error (exit 2).
- `calibrated`: parameter ID to a number or to `{"value", "admissible"}`. A parameter is admissible if it is finite and not negative (D21: a loss coefficient or a fouling resistance must not be negative) and the driver has not flagged it `false`. Every parameter listed for the gate in `targets.json` must be present.
- `steady_state` (optional): the driver's statement on section 4.4 (root of the steady residual, null transient). The checker does not evaluate it. If absent, the verdict says so; if either member is false, the gate fails.
