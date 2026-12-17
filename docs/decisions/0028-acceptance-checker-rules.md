# 0028. Acceptance checker: class C targets, unclassified quantities, parameter registry and admissibility, pressure scale, and the evidence for §4.4

Status: Accepted

Source: PLAN.md D28, PR #111

## Context

PR #111 (WP-ACC, issue #84) puts the D21 targets into `app/apr1400/validation/targets.json` and implements the D21 metric in `acceptance.py`. Five points were not stated in `steady-state.md` §4 and were settled provisionally by the checker:

1. a class C quantity that misses its target is printed as `calib. off` and does not decide the verdict;
2. quantities that §4.3 does not name (A2, the best-estimate A11, D1, D2, D5, D6, E3, E7) are carried as class R; the geometry lists of §2.1 and §2.6 as class I;
3. a calibrated parameter is admissible if it is finite and not negative; the parameter names are the PR's;
4. every absolute pressure, including the secondary pressures F4 and F11, uses the 110 psi scale;
5. §4.4 is not evaluated: the driver states two booleans, and if they are absent the exit status depends on the quantities only.

Evidence used: `steady-state.md` §2 and §4 on the integration branch (D21, D23); PR #111 at its head (`targets.json`, `acceptance.md`); ADR 0021, 0023, 0024 §6; T8 (PR #123) R7 and Remark 8.10; ADR 0026.

## Decision

### 1. A class C quantity that misses its target fails the gate

- A class C target is an equation of the solved system (D21, D22). A state in which it is not met is not the root that §4.4 requires, or the result file evaluates the quantity differently from the equation. Both are failures.
- **Every class C quantity is compared with the rule of §4.2 and fails the gate if it does not pass.** No new tolerance is introduced. The residual of the equation itself is covered by the certificate (Decision 5).
- One equation can have several printed quantities (the cold-leg temperature is A4, F2 outlet, B3 and B4). `targets.json` names, per parameter, the quantity that carries the equation (`equation_on`): A4 for the cold-leg temperature, A9 for the flow, A11, C1 to C4, F7. The other quantities of the group are compared in the same way and fail in the same way.
- Class C quantities remain outside the 1 % claim (§4.5): they are conditions of the gate, not predictions.

### 2. Classes of the quantities that §4.3 did not name

"Every quantity belongs to exactly one class" (§4.1). A default class is therefore not allowed; the checker's test fails for a quantity of §2 without a class in §4.3. The missing rows are:

| Quantity | IDs | M1 | M2 | Reason |
|---|---|---|---|---|
| Design thermal power including pump heat | A2 | R | R | Only the difference A2 − A1 is used, and it is class R |
| Core bypass flow, best estimate | A11 (2.4 %) | R | R | The target of the calibration is the design maximum, 3.0 % |
| Pump rated head and rated flow | D1, D2 | I | I | The homologous model passes through the rated point by construction (D23); WP-PUMP verifies it |
| Pump rotating inertia | D5 | I | I | Transient datum; does not act in a steady state |
| Pump rated suction temperature | D6 | I | I | Defines the density of the rated point. The model suction temperature is B3 (class C group of A4) |
| Pressurizer internal free volume | E3 | — | R | Inconsistent with E4 + E5 by 1.3 % |
| Initial level range of the safety analyses | E7 | — | R | A range of the safety analyses, not a value of this state |
| Geometry given with §2.1 and §2.6 | GC1–GC4, GS1–GS5 | I | I | Model inputs, as the text says |
| Fuel temperatures | FT1–FT4 | R | R | Already class R in §4.3 ("Fuel temperatures, §2.8") |

The identifiers GC, GS and FT of `targets.json` are adopted. These rows are added to §4.3.

### 3. Calibrated parameters: registry and admissibility

- **`targets.json` is the registry of the class C parameters.** The identifiers of PR #111 are adopted: `K_SG_PRIMARY`, `K_BYPASS`, `K_VESSEL_C1` to `K_VESSEL_C4`, `H_SECONDARY` (M1), `R_FOULING` (M2), `LEVEL_DOWNCOMER` (M2); seven at M1, eight at M2. WP-SS, WP-S1 and WP-S2 use these identifiers in inputs and result files. A parameter is added or renamed only together with §4.3.
- **Each entry declares its admissible interval, with the reason**, next to the fields T8 R7 asks for (magnitude, expected sign, `equation_on`):
  - form losses: $K\ge0$;
  - fouling resistance: $R\ge0$;
  - secondary heat transfer coefficient: $h>0$;
  - downcomer level: between the bottom and the top elevation of the downcomer of the model, both from WP-DATA.
- **A parameter is admissible iff it is finite and inside its interval.** The comparison is exact, without a margin. An inadmissible parameter fails the gate. "Finite and not negative" is this rule for the form losses and the fouling resistance; it is not sufficient for the other two.
- The driver's own `admissible: false` still fails the gate; `true` from the driver does not override the interval.
- The solve does not constrain the parameters (ADR 0026); a negative result is information about the model. For the fouling resistance D23 names the consequence (the economizer is resolved).

### 4. Pressure scale

- **The 110 psi scale applies to the pressures of the reactor coolant system:** A3, B1 to B7 and E1.
- **Secondary pressures (F4, F11) have no D21 scale.** F4 is class I and F11 is class R, so no verdict depends on one. The checker prints their difference in SI and in the DCD unit, without an error in percent.
- The test of the target file fails if a quantity of class P, C or G has no scale. A secondary pressure can become class P only by a recorded decision that sets its scale.

### 5. §4.4 is evaluated from evidence the driver writes

- **A gate verdict needs §4.4.** With `--gate`, a result file without the evidence below gives the verdict "fail: §4.4 not shown" and exit status 1. A comparison of quantities alone is a separate mode (`--quantities-only`), prints that it is not a gate verdict and never exits with the status of a passed gate.
- **Booleans are not evidence.** The driver writes, and the checker judges:
  - `steady_state.certificate`: the status of D24 §6 (`certified`, `not_certified`, `stalled`), the number of repeated solves and $\max_i\lvert F_i\rvert/(\gamma_nT_i)$. Item 1 of §4.4 holds iff the status is `certified`.
  - `steady_state.null_transient`: the duration and the three times it must exceed tenfold (loop transit, fuel rod, and at M2 the secondary residence time), the slab size, the time degree and the largest visible growth rate (ADR 0026 §2), the number of slabs and of initial-guess returns, and the largest absolute drift of every class P and class C quantity. The checker verifies the duration against the three times and each drift against one tenth of the tolerance of that quantity, with the tolerances of `targets.json`. Item 2 of §4.4 holds iff every drift passes and the duration is sufficient.
- The checker cannot verify that the numbers come from a run. That is the task of the gate review, which reruns the driver.

## Alternatives considered

- **Class C not gated** (as implemented). Rejected, see Decision 1: a gate could then pass on a state that is not the calibrated root.
- **A tighter tolerance for class C than for class P.** Rejected: it would be a new number, and the equation residual is already judged by the certificate.
- **Class R as the default for unlisted quantities.** Rejected: §4.1 allows no quantity without a class, and a silent default hides a gap of the specification.
- **D1, D2 as class R or P.** Rejected: the state is not at the rated point (91.7 % of rated flow, D23), so the model does not produce these values in the compared state; they are inputs of the pump model.
- **Admissible = finite and not negative for every parameter.** Rejected: a zero heat transfer coefficient and a level above the top of the downcomer would pass.
- **110 psi for every pressure.** Rejected: the scale is the primary pump pressure rise and has no meaning for the secondary side. No verdict changes, because F4 and F11 are not gated.
- **Attestation by booleans, or "not evaluated" with exit status 0.** Rejected: D21 makes §4.4 part of the claim, and a program that returns success without it would report a gate as passed that was not evaluated.

## Consequences

- **PR #111** changes: class C quantities gate (Decision 1) and `equation_on` is added; the classes of Decision 2 replace the default, and the default is removed; admissible intervals per parameter, with magnitude and expected sign (Decision 3); scale `none` for F4 and F11 and the test on scales (Decision 4); the `steady_state` evidence, its evaluation, the exit status and the `--quantities-only` mode (Decision 5); `acceptance.md` and the tests follow. Synthetic results in the tests include the evidence.
- **`steady-state.md`** (changed with this record): the rows of Decision 2 in §4.3; §4.1 names the admissible intervals; §4.2 restricts the pressure scale; §4.4 names the certificate, the slab size and the evidence; §4.5 lists class C among the conditions of the claim.
- **WP-SS, WP-S1, WP-S2** write the result file with the evidence of Decision 5 and use the identifiers of Decision 3. WP-DATA supplies the two elevations of the level interval.
- ADR 0021 is read with this record.
