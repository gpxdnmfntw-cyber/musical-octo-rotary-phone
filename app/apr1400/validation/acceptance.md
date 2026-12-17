# Acceptance checker for the APR1400 DCD steady state

Implements the metric of [steady-state.md](steady-state.md) section 4 (decision D21, ADR 0021, with the checker rules of D28, ADR 0028) as a program, so that the gates M1 and M2 of [docs/roadmap-dcd-steady.md](../../../docs/roadmap-dcd-steady.md) are evaluated by a program and not by hand. Work package WP-ACC, issue #84. Python, standard library only.

| File | Content |
|---|---|
| `targets.json` | Every quantity of steady-state.md section 2 in machine-readable form, and the registry of the calibrated parameters (D28) |
| `acceptance.py` | The checker: reads a results file, applies the rule per class, judges the evidence of section 4.4, prints a table and the gate verdict |
| `consistency.py` | The consistency checks of steady-state.md section 3, recomputed with the repository's IF97 reference (`if97_eval`) |
| `tests/acc/` | Tests: target file against steady-state.md, parameter registry, unit round trips, the rule, synthetic results with section 4.4 evidence, section 3 |

## Usage

```
python3 app/apr1400/validation/acceptance.py RESULTS.json [--gate M1|M2] [--quiet]
python3 app/apr1400/validation/acceptance.py RESULTS.json --quantities-only [--gate M1|M2]
python3 app/apr1400/validation/consistency.py build/src/eos/if97_eval
```

Exit status of `acceptance.py`: 0 the gate passes, 1 it fails, 2 a file is unreadable or malformed, 3 `--quantities-only` found no failed quantity or parameter. Without `--quantities-only` every run is a gate verdict (the gate from `--gate` or from the file). `--quantities-only` compares quantities and parameters only, prints "NOT A GATE VERDICT", does not evaluate section 4.4, and never exits with 0, the status of a passed gate (D28 decision 5). `consistency.py` exits 0 if every number of steady-state.md section 3 is reproduced at its printed precision.

## The rule

Only the rule of D21 is applied, with no other threshold. For a quantity with model value x, reference x_ref (SI), scale s and rounding r:

- pass if |x - x_ref| / s < 0.01, or |x - x_ref| <= r;
- s is |x_ref| for ratio quantities, the 60 F core temperature rise for any temperature, the 110 psi pump pressure rise for any reactor-coolant-system pressure (A3, B1-B7, E1; `scales` in `targets.json`);
- the secondary pressures F4 and F11.p have no D21 scale (scale `none`, D28 decision 4). They are class I and R; the checker prints their difference in SI and in the DCD unit, without an error in percent. A quantity of class P, C or G without a scale is an error of the target file;
- r is half the last printed digit of the DCD value in the reference unit (`print_step`), converted to SI.

The gate verdict is the claim of section 4.5:

- every class P and class G quantity passes;
- every class C quantity passes the same rule (`calib. met`); a class C quantity that does not (`calib. off`) or is missing fails the gate (D28 decision 1). A class C target is an equation of the solved system, so a miss means the state is not the calibrated root or the results file evaluates the quantity differently from the equation. No other tolerance is used, and class C stays outside the 1 % claim;
- every calibrated parameter of the gate is present and admissible (below);
- section 4.4 is shown and holds (below).

Class I is not compared, class R is printed with its difference and never affects the verdict. A class P, C or G quantity missing from the results file fails. A quantity marked `n/a` at the gate is not printed. Quantities are keyed by the IDs of steady-state.md section 2 (`B2.p`, `F2.out` for a quantity with several values in one row; `B4-B3` and `A2-A1` for the two differences, formed by the checker from their operands).

**Admissibility (D28 decision 3).** A calibrated parameter is admissible iff it is finite and inside the interval declared for it in `targets.json`, compared exactly, without a margin: form losses K >= 0, fouling resistance R >= 0, secondary heat transfer coefficient h > 0, downcomer level between the bottom and the top elevation of the downcomer of the model. An inadmissible parameter fails the gate. The driver's own `admissible: false` also fails; its `true` does not override the interval. The two level elevations come from WP-DATA and are not in `targets.json` yet; until they are, `LEVEL_DOWNCOMER` reads `INTERVAL NOT SUPPLIED` and gate M2 fails.

**Section 4.4 (D28 decision 5).** A gate verdict needs the evidence the driver writes to the results file; the checker judges it, booleans are not accepted.

- Item 1 holds iff `steady_state.certificate.status` is `certified` (D24 section 6).
- Item 2 holds iff the null-transient duration is at least ten times the longest of its reference times (loop transit, fuel rod, and at M2 the SG secondary residence time), and the largest absolute drift of every class P and class C quantity of the gate is at most one tenth of its D21 tolerance max(0.01 s, r). A missing drift or reference time fails.
- A results file without `steady_state`, or without one of its two members, gives "fail: section 4.4 not shown" and exit status 1.
- Slab size, time degree, largest visible growth rate (D26), slabs, initial-guess returns, repeated solves and the scaled residual are printed, not judged. Growth rates above the largest visible one are not tested by the null transient (D26).

The checker cannot verify that the numbers come from a run; that is the task of the gate review, which reruns the driver.

## Target file

`targets.json` (version 2): `quantities`, one object each, with `id`, `name`, `dcd_printed` (as printed), `dcd_value` and `dcd_unit`, `si_value` and `si_unit` (exact conversion, units in `acceptance.py`), `si_printed` (the SI number of steady-state.md), `dcd_alt` (the DCD's second unit system), `print_step`, `class` (`M1` and `M2`: `I`, `C`, `P`, `G`, `R` or `n/a`), `scale` (`self`, `none` or a key of `scales`), `source` (a list of chapter, ADAMS accession, table, page; a page of `null` means steady-state.md names the table without a page), `same_as` (below) and notes. `tests/acc/test_acceptance.py` checks the file against the tables of steady-state.md (IDs, printed numbers, SI numbers, classes), so the two cannot drift, and checks that the conversions reproduce the printed numbers within their printed precision.

**Classes (D28 decision 2).** Every quantity has exactly one class, from a row of steady-state.md section 4.3; there is no default class. The test fails for a quantity of section 2 without a class in section 4.3. The only exception is a quantity that repeats the printed value of another one (`same_as`: the B-row mass flows that repeat A9, A14, A15, and the pressurizer temperature B1.T that repeats E2); it takes the class of the quantity it repeats, and the test checks that the value and the class agree. The IDs of the geometry lists (`GC1`-`GC4`, `GS1`-`GS5`, class I) and of the fuel temperatures of section 2.8 (`FT1`-`FT4`, class R) are assigned in `targets.json` and adopted by D28.

**Calibrated parameters (D28 decision 3).** `calibrated_parameters` is the registry of the class C parameters; WP-SS, WP-S1 and WP-S2 use these identifiers in inputs and results files: `K_SG_PRIMARY`, `K_BYPASS`, `K_VESSEL_C1` to `K_VESSEL_C4`, `H_SECONDARY` (M1), `R_FOULING` (M2), `LEVEL_DOWNCOMER` (M2); seven at M1, eight at M2. A parameter is added or renamed only together with steady-state.md section 4.3. Each entry has:

- `gates`, `calibrates` (the class C quantities of its equation group) and `equation_on` (the quantity that carries the equation: A9, A11, C1-C4, A4, F7);
- `admissible`: `lower`, `upper` (a number; `null` for unbounded; a string names who supplies a bound that is not there yet, here `WP-DATA`), `lower_closed`, `upper_closed`, and the `reason`;
- `magnitude` (the declared non-zero D17 magnitude, T8 R7) with `magnitude_basis`, and `expected_sign` of d(target)/d(parameter) (T8 section 8.4; verified by WP-SS after stage 1, not by this checker).

The level bounds are placeholders until WP-DATA (#79) supplies them. The test `test_level_interval_supplied_by_wp_data` records this gap as a **strict expected failure** (`unittest.expectedFailure`), under decision D40 (ADR 0040, recorded in PR #136): once the bounds are in the file it reports an unexpected success, which fails a `unittest` run, and the marker must be removed. ADR 0040 §2 allows such a marker only if it records a missing input of a named open work package (never a numerical result), is strict, asserts the final condition, has an ordinary test showing that the dependent gate fails without the input (`test_m2_cannot_pass_with_the_level_interval_not_supplied` and `test_targets_file_m2_fails_on_the_level_interval`), is named in a recorded decision (D40), and is listed by name in the D37 evidence of the pull request. A gate does not close while such a marker is on its path; this one is on the path of M2.

The magnitude of `LEVEL_DOWNCOMER` (11.54 m) is `sg.tube_top_elevation`, an elevation above the reactor vessel nozzle centreline, accepted as an order only. It does not depend on the datum once WP-DATA supplies the bounds: the magnitude then becomes `upper - lower`, in the change that removes the marker, and the registry test checks that relation (ADR 0040 §2).

## Results file

JSON, written by the steady-state driver (WP-SS, WP-S1, WP-S2). Values are in the `si_unit` of each quantity in `targets.json`; times in s, growth rates in 1/s.

```json
{
  "gate": "M2",
  "quantities": {"A1": 3983.0, "A5": 597.04, "B2.p": 15.444, "G1": 164.48},
  "calibrated": {"K_BYPASS": {"value": 12.3, "admissible": true}, "K_VESSEL_C1": 4.1},
  "steady_state": {
    "certificate": {"status": "certified", "repeated_solves": 1, "max_scaled_residual": 0.31},
    "null_transient": {
      "duration": 880.0,
      "reference_times": {"loop_transit": 15.2, "fuel_rod": 6.1, "sg_secondary_residence": 87.4},
      "slab_size": 0.012, "time_degree": 1, "max_visible_growth_rate": 500.0,
      "slabs": 73334, "initial_guess_returns": 73334,
      "drift": {"A5": 1.2e-6, "A9": 0.03, "F1": 0.0001}
    }
  }
}
```

- `gate` is optional if `--gate` is given; the two must agree.
- `quantities`: ID to value. An ID that is not in `targets.json`, or is a derived one, is an error (exit 2).
- `calibrated`: parameter ID to a number or to `{"value", "admissible"}`. Admissibility as above. Every parameter listed for the gate in `targets.json` must be present.
- `steady_state.certificate`: `status` (`certified`, `not_certified` or `stalled`, D24 section 6), `repeated_solves`, `max_scaled_residual` = max_i |F_i|/(gamma_n T_i). `max_scaled_residual` may be `null` (not available, D48 / ADR 0048): it is printed `n/a`, the status decides item 1, and a `certified` file with `null` fails item 1; it is not a format error (exit 1, not 2).
- `steady_state.null_transient`: `duration`, `reference_times` (`loop_transit`, `fuel_rod`, and at M2 `sg_secondary_residence`), `slab_size` (Delta t_c of D26), `time_degree`, `max_visible_growth_rate` (z*_{N_t}/Delta t_c), `slabs`, `initial_guess_returns`, and `drift`: ID to the largest absolute drift of that quantity during the null transient, for every class P and class C quantity of the gate.
- The version 1 members `residual_root` and `null_transient: true` are rejected (exit 2): booleans are not evidence.
