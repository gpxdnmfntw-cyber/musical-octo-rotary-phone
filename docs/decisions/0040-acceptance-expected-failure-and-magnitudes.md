# 0040. Acceptance checker: the missing level interval as a strict expected failure, and the declared parameter magnitudes

Status: Accepted

Decision authority ruling under D20 on two points of PR #111 (WP-ACC, issue #84) after it applied D28 (ADR 0028). ADR 0028 itself is unchanged; the ruling comment on PR #111 that applied it is made precise in Decision 1.

## Context

D28 made `targets.json` the registry of the calibrated parameters, each with an admissible interval and a declared magnitude (T8 Remark 8.10). The interval of `LEVEL_DOWNCOMER` is the bottom and top elevation of the model downcomer, which WP-DATA (#79) has not supplied. The ruling comment on PR #111 (item 2 of the required changes) said that the bounds "may be placeholders that fail the target-file test until WP-DATA supplies them". PR #111 marks that one test as an expected failure instead of letting it fail, and asks which is meant. It also asks for a review of the four magnitudes it declared.

### Evidence

**E1. The marker is strict.** `tests/acc/test_acceptance.py` at `31cdc2c` uses `unittest.expectedFailure` on `test_level_interval_supplied_by_wp_data`. Run for this decision: 51 tests, OK, 1 expected failure. A test marked this way that passes makes the run fail (`unexpected success`, `wasSuccessful()` false; checked with Python 3.13). So the marker cannot stay once the bounds exist.

**E2. The gate does not depend on the marker.** With the real `targets.json` and reference results: M1 passes, with no failed parameter; M2 fails with `failed parameters: LEVEL_DOWNCOMER` and `INTERVAL NOT SUPPLIED` (run for this decision). Two ordinary tests assert this (`test_m2_cannot_pass_with_the_level_interval_not_supplied`, `test_targets_file_m2_fails_on_the_level_interval`). `LEVEL_DOWNCOMER` belongs to M2 only.

**E3. What a failing test costs.** Under D37 a pull request is merged only if every test of the merge result passes. `acc_targets_and_checker` is one CTest test; if it failed, no pull request could be merged after PR #111 until WP-DATA delivers, or the rule of D37 would be broken on every merge.

**E4. The magnitudes** (`targets.json`):

| Parameter | Magnitude | Basis given | Check |
|---|---|---|---|
| six form losses K | 1 | order of one loss coefficient | a loss coefficient is the pressure loss in units of the dynamic head at its reference area (ADR 0033 §2) |
| `H_SECONDARY` | 7.541 kW/(m² K) | overall evaporator coefficient F12 | 1,328 Btu/(hr ft² °F) × 5.678263 = 7,540.7 W/(m² K) |
| `R_FOULING` | 0.1326 m² K/kW | 1/F12, the total resistance | 1/7.5407 = 0.13261 |
| `LEVEL_DOWNCOMER` | 11.54 m | "order of the height of the tube bundle: apex of the equivalent U-tube" | 11.54 m is `sg.tube_top_elevation` of WP-DATA (DCD Table 4.4-8), an elevation above the reactor vessel nozzle centreline. The tubesheet is at 2.05 m, so the bundle is 7.98 + 1.507 = 9.49 m high |

**E5. What a magnitude does** (D17, T8 Remark 8.10). U_θ scales the parameter in KINSOL's step test and enters the row magnitudes T = Σ|J|U. It is not a tolerance, a bound or an initial value. The step test resolves a parameter to u^(2/3) U_θ ≈ 3.7 × 10⁻¹¹ U_θ, so a magnitude that is wrong by a factor of 100 still resolves the parameter to 10⁻⁸ of its value.

**E6. Expected sizes of the calibrated values.** ADR 0023 §7 estimates a boiling coefficient near 30 kW/(m² K) with no fouling, four times the magnitude of `H_SECONDARY`. ADR 0036 computes a fouling resistance of +10.7 × 10⁻⁶ m² K/W with the Gorenflo law, which is 0.08 of the magnitude of `R_FOULING`, and values down to −3.6 × 10⁻⁶ with a law that was not admitted. The fouling resistance can therefore be zero or change sign within the cases already computed.

## Decision

### 1. The expected-failure marker is accepted

`test_level_interval_supplied_by_wp_data` stays marked as an expected failure until WP-DATA supplies the bounds. Item 2 of the ruling comment on PR #111 is read as: the gap is recorded by a test that fails, the marker makes the failure expected, and the marker is strict.

Reasons: the gate cannot pass in either form (E2); the marker removes itself (E1); a test that fails outright would stop every merge for a reason that no pull request can fix (E3), or teach everyone to merge with a red test.

### 2. Rule for expected failures

An expected-failure marker is allowed in this repository only if all of these hold:

1. it records a missing input that a named open work package or issue supplies; it is never used for a numerical result, an order, an identity or a platform difference;
2. it is strict: a pass of the marked test fails the run;
3. the test asserts the final condition, so that it needs no change when the input arrives, only the removal of the marker;
4. an ordinary test shows that the gate or function that depends on the input fails without it;
5. a recorded decision names the marker, and the marker names the decision and the issue;
6. the evidence of D37 lists it by name on every pull request.

A gate does not close while an expected failure exists in the tests on its path. The marker of Decision 1 is the only one at present and is on the path of M2.

### 3. Magnitudes

- **K = 1: accepted** for the six form losses. The loss coefficient is its own natural unit (E4). In the momentum rows the loss is small against the pressure terms, which set the row magnitude, so a calibrated K of 10 or 0.1 changes no scale that matters (E5).
- **`H_SECONDARY` = 7.541 kW/(m² K): accepted.** A value taken from the DCD, of the right order (E6). The basis text is right as it is.
- **`R_FOULING` = 0.1326 m² K/kW: accepted, and it is the right kind of magnitude.** The parameter can be zero (E6), so it has no magnitude of its own (T8 Remark 8.10, PR #123); the total resistance of the wall it is added to is the scale against which a change of R matters.
- **`LEVEL_DOWNCOMER` = 11.54 m: accepted as an order, with two corrections.**
  1. The basis text is corrected now: 11.54 m is the elevation of the tube apex above the reactor vessel nozzle centreline, not the height of the bundle (9.49 m above the tubesheet) (E4).
  2. A level is an elevation, and a magnitude must not depend on the datum. When WP-DATA supplies the bounds, the magnitude becomes `upper − lower`, the height of the model downcomer, in the same change that removes the marker. The registry test then checks that relation.
- **Reported by the steady-state driver (WP-SS):** for every calibrated parameter the ratio |θ|/U_θ at the certified state, next to the value. A ratio far from one is information for the next revision of the registry; it is not a failure and no bound is set on it (D16).
- A magnitude is changed in `targets.json` with its basis, without a new decision, as long as it stays a positive number with a stated basis. It is not tuned to make a solve converge; if a solve depends on it, that is reported to the decision authority.

## Alternatives considered

- **Let the test fail outright** (the wording of the ruling comment). Rejected (Decision 1, E3).
- **Skip the test.** Rejected: a skipped test does not run, so it would not report when the bounds arrive.
- **Remove the test until WP-DATA delivers.** Rejected: the gap would be recorded in prose only.
- **Put provisional bounds into the file** (for example the tubesheet and the apex). Rejected with the ruling on PR #111 ("do not invent values"): the downcomer of the model is an assumption of WP-DATA (U8), and invented bounds would let M2 pass on them.
- **A magnitude for `R_FOULING` from the expected fouling value** (about 0.01 m² K/kW). Rejected: the expected value depends on the boiling law (E6) and can be zero.
- **Magnitudes from the first iterate of the solve.** Rejected: parameters start at zero or at a guess, and T8 Remark 8.10 requires a declared value for that reason.

## Consequences

- PR #111: the basis text of `LEVEL_DOWNCOMER` (Decision 3); the docstring of the marked test names this record and issue #79; `acceptance.md` cites this record for the marker. No other change.
- WP-DATA (#79, PR #98): supplies the bottom and top elevation of the model downcomer; the change that enters them removes the marker and sets the magnitude to their difference.
- WP-SS (#88): reports |θ|/U_θ.
- `tools/ci/local_ci.sh` (PR #127): the summary lists expected failures by name (D37 §4).
- ADR 0028 is unchanged.
