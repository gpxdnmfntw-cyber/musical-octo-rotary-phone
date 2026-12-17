# 0036. Steam generator bundle: friction multiplier Φ, and the boiling law against the D21/D23 calibrations

Status: Accepted

Source: PLAN.md D36, PR #120

Decision authority ruling under D20 on the open item of T9 (PR #120, issue #90). The decisions T9-D1 to T9-D9 are recorded in the chapter and are not re-decided here.

## Context

T9-D7 defines the wall friction per phase with a multiplier Φ, baseline Φ = 1, and leaves the choice for the steam generator bundle open (T9 §10 item 2). T9-D3 takes Gorenflo as the baseline nucleate boiling law. ADR 0021 and ADR 0023 §7 calibrate the cold leg temperature at M2 with a fouling resistance, which must not be negative, and the secondary inventory with the downcomer level.

### Evidence

**E1. What Φ acts on.** T9 §4 and §7.3: with Φ = 1 the two-phase multiplier is 55 to 79 % of the Müller-Steinhagen–Heck form over x = 0.02 to 0.30 (textbook forms; originals not read). A factor 2 in Φ changes the bundle friction pressure drop by 17.5 %. The friction sets the circulation flow together with the separator and loop loss coefficients; −10 % of mass flux is −5 % of bundle mass; the bundle holds about 21 % of the inventory F7.

**E2. Nothing identifies Φ.** The DCD values read so far contain no circulation ratio and no bundle pressure drop (ADR 0023 §7: the recirculation ratio is reported). The loss coefficient of the recirculation loop is already an assumption with a range of × 0.5 to × 2 (U8), and acts on the same balance.

**E3. No class P quantity depends on Φ to first order.** T9 §7.1 and §7.4: the steam flow follows from the energy balance (1131.3 against 1130.8 kg/s); the inventory is calibrated by the level.

**E4. Boiling law and fouling.** T9 §7.2, in 10⁻⁶ m² K/W, with a Dittus–Boelter primary film of 33.0 and a tube wall of 65.4 under the DCD total of 132.6: residual for fouling +10.7 (Gorenflo), +10.8 (Thom), +1.6 (Jens–Lottes), −8.1 (Chen with suppression). With the Gnielinski primary film of ADR 0032 E3 (+1.8): +8.9, +9.0, −0.2. With the tube conductivity 5 % lower as well (+3.4, assumption U30): +5.5 for Gorenflo and −3.6 for Jens–Lottes.

**E5. Agreement with ADR 0023.** ADR 0023 §7 estimated that the DCD coefficient "leaves a boiling coefficient near 30 kW/(m² K) with no fouling". The boiling-side resistances of T9 correspond to 42.6 (Gorenflo), 42.7 (Thom) and 30.7 kW/(m² K) (Jens–Lottes), referred to the outer surface. Jens–Lottes sits at the threshold of ADR 0023; Gorenflo and Thom are above it by about 40 %. ADR 0023 E8 needs an overall coefficient of 7.57 kW/(m² K) over the whole area; T9 uses the DCD evaporator value 7.541. The two differ by 0.4 %.

## Decision

### 1. Φ for the steam generator bundle

- Φ = 1 at M2.
- Φ is not a calibration parameter: ADR 0021 allows one free parameter per calibrated target, and there is no target for the circulation flow.
- Φ is assumption U33 of `steady-state.md` §5 with the range 1 to 2 as a constant multiplier. The upper end covers the documented low bias of the baseline (1/0.55 = 1.8). The gate report gives the recirculation ratio, the bundle mass and the calibrated level at both ends, next to the U8 range.
- A mixture correlation enters through Φ, as T9-D7 provides, only after its source has been read (ADR 0030 §2) and by a recorded decision.
- The choice is reopened if a circulation ratio or a bundle pressure drop for this steam generator is found in a source that was read, or if the calibrated level leaves the range that the DCD gives for normal operation.

### 2. Consistency of T9-D3 with the calibrations of D21 and D23

- T9-D3 is consistent with ADR 0021 and ADR 0023. With Gorenflo the fouling resistance is positive under every combination of E4, so the calibration is admissible and the economizer need not be resolved for that reason (ADR 0023 §7).
- Jens–Lottes is not admissible as the law of the M2 gate: its residual is within the uncertainty of zero and negative under the sensitivity cases. It stays selectable.
- The M2 gate uses Gorenflo. The gate report gives the fouling resistance with Gorenflo and with Thom, for both single-phase correlations of U31 and across the range of U30.
- The budget of T9 §7.2 is a zero-dimensional estimate with mean values. If the model's own calibrated fouling resistance is negative with Gorenflo, ADR 0023 §7 applies as written: the economizer is resolved by a recorded decision.
- T9 §7.2 and ADR 0023 §7 name different tube conductivities (17.3 and 17.5 W/(m K)). Neither is an input; the model value is the alloy 690 series of `stdg::heat` (ADR 0032 §4).

## Alternatives considered

- **Φ from Müller-Steinhagen–Heck or Friedel.** Rejected for now: the originals were not read, the forms are tube-flow correlations applied to a bundle, and nothing in the DCD data read so far tests the result.
- **Φ calibrated on the inventory instead of the level.** Rejected: the level is the parameter of ADR 0021, and two parameters for one target is not a determined system.
- **Φ calibrated on an assumed circulation ratio.** Rejected: the target would be invented.
- **Jens–Lottes as the baseline because a DCD search excerpt names it.** Rejected: the excerpt concerns the fuel cladding and was not read (ADR 0032 §1); for the bundle the law leaves no room for fouling (E4).

## Consequences

- T9 §10 item 2 is closed by this record; T9 §4 refers to it.
- New assumption U33 in `steady-state.md` §5.
- WP-S2 (#95) reports the quantities of §1 and §2.
- PLAN.md §3b still has no rows for T7 to T9; the lead adds them when the chapters merge.
