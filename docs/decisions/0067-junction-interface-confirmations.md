# 0067. WP-JCT: elevation rule, open end, multiplicity, area jumps, the kink at zero port velocity, negative pressure, and what is left out

Status: Accepted

Source: issue #87 (ruling requests 8 to 14 of PR #150), review 6384988516, issue #159 items 4 and 7, ADR 0018, ADR 0019, ADR 0057

Summary: **Seven choices of PR #150 are confirmed as implemented, with three corrections.** Confirmed: the elevation rule of T6 §3.4; the open end without a prescribed flux; `multiplicity <n>` in a pipe block; the rejection of a flowing area jump on a pipe face by a round-off bound; the frozen branch of the upwind switch at u\* = 0. Corrections: `multiplicity` is a positive integer; `outflow` requires its backflow temperature in the format as in the code; the open end gets the discharge coefficient that D18 names, as a follow-up. `euler::to_primitive` still rejects p ≤ 0 on the integration branch against D19: that is a defect of merged code and is fixed in its own pull request. Friction, heat, an EOS without closed forms and the pump are assigned in ADR 0068; valves follow issue #68. ADR 0067.

## Context

- Requests 8 to 14 of PR #150 and the review, which raised no objection to them. Issue #159 item 4: the open end has no C_D although ADR 0018 item 2 names it as the one break input; `docs/net-format.md` makes `T=` of `outflow` optional while `EulerNetwork` requires it. Item 7: with the dead ends of `primary.net` exactly at u\* = 0 the assembled Jacobian differs from central differences by 6.1e2 of the uncertainty (frozen branch against the mean of the two sides), and by 5.3e-3 with flow at every port.
- ADR 0019 §1: "There is no condition on the sign of p". `include/stdg/euler/state.hpp` at the integration tip `c9d6730` still has `if (!(value(w.p) > 0)) w.status = eos_status::invalid;` (read for this record). PR #150 scales its difference steps for stiffened water to stay clear of it.
- T6 §11 item 7: the entropy consistency of the elevation rule for flow through a stratified node is open. ADR 0057: no sign of the entropy is asserted where no discrete inequality is proved.
- No computation was run for this record.

## Decision

1. **Elevation rule (request 8).** Kept: the node is seen at a port as p_J − ρ_J Δφ and h_J − Δφ, and the energy carried into the node is H\* + Δφ per unit mass. It conserves total energy through the node and balances rest (review item 3: 1.3e-3 of the bound on `primary.net`). Its entropy statement stays open in T6; the entropy production of each node per slab is a reported indicator and no sign is asserted (ADR 0057).
2. **Open end (request 9).**
   - The open end has no flux cap and no prescribed flux (ADR 0018 item 1).
   - It gets the discharge coefficient of ADR 0018 item 2 as an input on the area, with the value 1 when not given (1 is the absence of a contraction, not a chosen number). This is issue #159 item 4 and does not hold PR #150: gate M1 has no break.
   - `outflow` requires `T=`: a boundary that cannot state its backflow state cannot return a frame when the flow reverses. `docs/net-format.md` is corrected in PR #150.
   - The callbacks `density_from_temperature(p, T)` and `massflow_density(T)` are accepted until the port thermodynamics come from an EOS with a temperature (ADR 0068 §4); they are then removed.
3. **Multiplicity (request 10).** Key `multiplicity <n>` in a pipe block. The pipe is solved once as one path; its port fluxes enter the node balances n times; totals count it n times; a heat structure on the pipe has the same multiplicity (ADR 0051). n is a positive integer; 0, a negative or a non-integer value is an input error. A `tests/net` case covers the parser.
4. **Area jump on a pipe face (request 11).** Kept: a jump beyond `rounding_bound(4 (N+1))` times the sum of the area coefficients of the two elements is rejected, because a flowing area change is a two-port node (T6 §2.3). The bound is a round-off bound. `allow_face_area_jumps` is for rest tests only.
5. **Kink at u\* = 0 (request 12).** The Jacobian takes the branch of the current sign (T1 C10), and u\* = 0 belongs to the branch u\* ≤ 0, in the residual, in the assembled Jacobian and in the matrix-free product alike (ADR 0077 §3). No smoothing is added: a blend width would be a chosen number (D16). Reported per slab: the number of ports whose u\* changed sign. Ports that sit at zero in a steady state belong to stagnant branches, which the steady solve treats by ADR 0070.
6. **Negative pressure (request 13).** ADR 0019 stands. The test `p > 0` in `euler::to_primitive` is removed in a pull request of its own (risk R2, the header is shared), by the chain that owns the L1-B slab; the lead labels it. That pull request adds a stiffened-gas state with p < 0 and p + p_∞ > 0 that is `in_table`. PR #150 then drops the scaling of its difference steps in a follow-up.
7. **Not in PR #150 (request 14).** Wall friction, form losses inside pipes, heat sources, an EOS without closed forms and the homologous pump: owners in ADR 0068. Valves: issue #68 item 4, a WP-JCT follow-up after the M1 pieces; a valve stroke is an RT1 scenario (ADR 0052 §3), not an M1 input.

## Alternatives considered

- **A smoothed upwind switch.** Rejected (item 5).
- **A hydrostatic or entropy-fixed elevation rule now.** Not adopted: no defect is measured, and the open item is theory.
- **Leave `to_primitive` until an IF97 case needs it.** Rejected: the code contradicts a decision in force, and liquid under tension is a state a tripped pump can produce.

## Consequences

- PR #150: the `outflow` line of `docs/net-format.md`, the integer check of `multiplicity` with its parser test, the tie rule of item 5 stated in `docs/jct.md`. None of the other items changes its code.
- New pull request for item 6. Issue #159 keeps items 4 and 7.
