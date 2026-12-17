# 0021. Target: APR1400 DCD steady state and the 1 % acceptance metric

Status: Accepted

Source: PLAN.md D21

## Context

The user set the goal: the project works autonomously until stdg matches the APR1400 DCD steady state to better than 1 %. D10 (ADR 0010) names the DCD as the target but defines no steady state and no measure. "1 %" is not defined until the quantities, their reference values, their scales and the status of tuned parameters are fixed.

Evidence, from APR1400-K-X-FS-14002-NP Rev. 3 (ADAMS ML18228A651, ML18228A652, ML18228A657, ML18228A662), tables read as recorded in `app/apr1400/validation/steady-state.md`:

- The DCD tabulates one full-power state, at the design minimum flow (Chapter 5 Table 5.1.1-2). No numerical best-estimate flow was found in the text searched.
- The state is self-consistent to about 0.2 % in its energy balances when checked with IAPWS-IF97.
- Temperatures are printed to 1 °F, which is ±0.8 % of the 60 °F core temperature rise. Loop pressures are printed to 10 psia, against a pump pressure rise of 110 psi.
- The DCD publishes no loss coefficients and, in the text searched, no pump homologous curves and no fouling resistance.

## Decision

- The target is the full-power state at design minimum flow. The reference values and their sources are in `app/apr1400/validation/steady-state.md`, which is the single place where they are kept.
- Each quantity is classified as input, calibrated, predicted, geometry check or reported. A calibrated quantity is met by one named free parameter that the DCD does not publish, enforced as an equation; the parameter is reported and must be admissible; it does not count as a prediction.
- A predicted quantity passes if its error is below 1 % of its scale or within the rounding of the printed DCD value.
- Scales: the reference value itself for flows, powers, heat rates, masses, volumes and segment pressure losses; the core temperature rise (60 °F) for temperatures; the pump pressure rise (110 psi) for process-point pressures.
- The compared state is a root of the steady residual with KINSOL default tolerances and D17 scaling, and it must hold in a null transient.
- The goal is met when the M2 column of the classification passes (ADR 0022).

## Alternatives considered

- Relative error of every quantity on its own absolute value. Rejected: 1 % of an absolute temperature is 5.6 K and 1 % of the system pressure is 22.5 psi, a fifth of the loop pressure drop. Any model would pass.
- Best-estimate flow as the target. Rejected: no value is published in the parts read; it would have to be invented.
- Flow, pressure losses and cold leg temperature as predictions. Rejected: they depend on loss coefficients and fouling that are not public. Treating a tuned result as a prediction would make the 1 % claim false.
- Unlimited calibration, as is common practice when a system code input is brought to steady state. Rejected: with enough tuned parameters every quantity matches. One parameter per calibrated target, declared in advance, keeps the predictions meaningful.
- No rounding allowance. Rejected: the reference itself is uncertain by its rounding, in some cases by more than 1 % of the scale.

## Consequences

- The 1 % claim is about the predicted quantities only, and every report of it must list the calibrated parameters.
- Hot-rod fuel temperatures, steam nozzle outlet conditions and the pressurizer level are reported, not gated, for the reasons given in the target file.
- A change of class of any quantity needs a recorded decision.
- An acceptance checker (work package WP-ACC) implements the metric so that the gates M1 and M2 are evaluated by a program, not by hand.
