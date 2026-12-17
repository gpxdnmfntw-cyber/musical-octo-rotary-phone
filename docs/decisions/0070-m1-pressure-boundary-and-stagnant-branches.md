# 0070. Gate M1: the pressurizer as a pressure boundary, and stagnant branches in the steady solve

Status: Accepted

Source: issue #89 (design-brief item B3 of PR #153), issue #159 item 7, T8 Prop. 3.4, Remark 3.5, R9 and Q4, ADR 0026 §5, ADR 0046

Summary: **At M1 the `PZR` volume is replaced by a reservoir at the upper end of the surge line, and the surge line and the upper-head stub are declared stagnant branches whose temperature is a class I input.** The reservoir pressure is the pressurizer pressure plus the weight of a stagnant saturated column from the level to the surge-line end. A branch without throughflow has an undetermined temperature in the steady equations (T8 Prop. 3.4, Remark 3.5), so the steady Jacobian of the network as drawn is singular whatever the pressure boundary is. In the steady solve the energy rows of a declared stagnant branch are replaced by its declared temperature; the certificate is still evaluated on the unmodified residual; the rank check must be regular on the system that is solved. No border is needed at M1. ADR 0070.

## Context

- Issue #89: "Pressurizer as a pressure boundary at 2,250 psia". T8 R9: M1 uses a pressure boundary; the prescribed node state with one border pair is the M2 design (D26). `primary.net` has `volume PZR V=67.96 z=14.41 SURGE:end`, a closed system.
- Design-brief B3: `reservoir p= T=` at the SURGE end (z = 6.08 m) with p = p_A3 + ρ_sat(A3) g (14.14 − 6.08), ρ_sat from IF97.
- T8 Prop. 3.4 and Remark 3.5(1): "In a branch without throughflow and without heat exchange the temperature profile is not determined by the steady equations. Gravity reduces the kernel but does not remove it … The model must fix their thermal state: a heat structure with losses, or a declared temperature as an input (class I)." T8 Q4 mentions moving the elements of a stagnant branch to the border.
- `primary.net` has two such branches in the steady state: SURGE (to the pressure boundary) and UHP with the dead-end volume UH. Issue #159 item 7: their ports sit exactly at u\* = 0.
- ADR 0026 §5: a rank-deficient steady Jacobian means that the gate cannot be evaluated.
- Review 6384988516 item 3: hydrostatic rest of `primary.net` is a root of the network residual to 1.3e-3 of the bound.
- No computation was run for this record. That the replacement of item 3 makes the Jacobian regular is argued, not measured; item 5 says what happens if it does not.

## Decision

1. **Pressure boundary (B3).** `PZR` becomes `reservoir p= T=` at the end of SURGE. p = p(A3) + ρ_sat g Δz with ρ_sat the saturated liquid density at A3 from IF97 and Δz from the level (14.14 m) to the SURGE end (6.08 m). T is the saturation temperature at A3. The pressurizer volume leaves the M1 flow model and stays in the class G accounting as a component volume. `primary.net` is changed in PR #153, with the derivation next to the statement. The mass of the model is then not an invariant and no border pair is used (ADR 0046 does not apply at M1).
2. **Declared stagnant branches.** The case declares SURGE, and UHP with UH, as stagnant, each with a temperature:
   - SURGE: the reservoir temperature of item 1;
   - UHP and UH: the DCD hot-leg temperature A5, as an assumption of the model.
   Both are class I inputs and are added to the assumption list of `steady-state.md` §5, with the range from the cold-leg temperature A4 to the saturation temperature at A3 and the sensitivity rule of ADR 0023 §11. The values and the range are judgement of this record: no public figure for either temperature was read. They act on class P quantities only through the weight of the surge column on the hot-leg pressure; the gate report gives that shift across the range.
3. **Steady solve.** In `steady::NetworkSteady` the energy rows of the pipes and of the dead-end node of a declared stagnant branch are replaced by "temperature equals the declared temperature". Mass and momentum rows are unchanged, so the branch finds its own discrete hydrostatic state under the pressure of the node it hangs on.
4. **Certificate and null transient.** The certificate of D24 §6 is evaluated on the unmodified steady residual of the whole network, replaced rows included: at rest the energy rows of a stagnant branch vanish, and the certificate shows it or the state is `not_certified`. The null transient runs the unmodified transient model.
5. **Rank check.** The check of D26 §5 is run on the system of item 3 and must be regular. If it is deficient the singular vector returns to the decision authority, as D26 §5 says; the next option is T8 Q4.
6. **A branch declared stagnant must be stagnant.** The driver reports the largest |u| in each declared branch at the certified state against its rounding bound; above the bound the state is `not_certified`.
7. **M2 is not changed by this record.** The two-phase pressurizer node with its border pair is the design of D26.

## Alternatives considered

- **Keep `PZR` as a single-phase volume with a mass border** (ADR 0046). Rejected for M1: issue #89 and T8 R9 ask for a pressure boundary, and the border adds an unknown for no predicted quantity.
- **Remove the stagnant pipes from the M1 network and carry their volume in a node.** Rejected: the null transient and RT1 need the same network, and the surge column sets the hot-leg pressure.
- **Let the continuation keep the temperature of the initial guess** (what T8 Remark 3.5 says would happen). Rejected: the unshifted Jacobian is singular, so the rank check fails and the result depends on the guess.
- **Heat losses to fix the temperature.** Rejected: no public data, and a new parameter.

## Consequences

- PR #153: items 1 and 2 (data, assumption list, report). P3 of ADR 0068: items 3 to 6, with a test on a loop with a dead-end stub and a reservoir branch (regular rank check, certified, null transient at the initial guess).
- Issue #159 item 7 is answered for the steady solve.
