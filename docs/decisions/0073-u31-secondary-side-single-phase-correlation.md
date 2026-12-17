# 0073. Single-phase convection on the secondary side of the steam generator: Dittus–Boelter with n = 0.4, and U31 extended to it

Status: Accepted

Source: issue #92 (WP-CLOS decision request 1), PR #120 (proposal of the T9 fix round to extend U31), review 6383135407 item B3(b), ADR 0030 §3, ADR 0032 §1 and §2, ADR 0036

Summary: **At M2 the single-phase Nusselt function of both phase channels on the outside of the steam generator tubes is Dittus–Boelter with n = 0.4, multiplier 1, Nu_lam = 48/11 and the bounds 2300 and 10⁴; Gnielinski is the sensitivity case; this is assumption U31, which now covers every surface of the plant model.** The closures still require the name and have no default. It is the form the T9 budget was computed with. No bundle correction factor is applied, because none has been read; what it would change is inside the calibrated fouling resistance. The source item is the one ADR 0030 §3 already gave to WP-HS: one reading of a source that prints the correlation covers all surfaces, and neither gate closes before it. ADR 0073.

## Context

- ADR 0032 §1: the correlation is a named input of each surface; the APR1400 model uses Dittus–Boelter with n = 0.4 on the fuel rods and 0.3 on the tube side; Gnielinski is the sensitivity case (U31). ADR 0032 §2: the C³ blend to Nu_lam, exported as `nusselt(Re, Pr, options)` for the T9 closures. Neither names the secondary side.
- T9-D2: convection in each phase channel from the single-phase Nusselt function at the phase velocity. T9 §3.2 and §9 at `a0f5258` name Dittus–Boelter, n = 0.4, multiplier 1, Nu_lam = 48/11, bounds 2300 and 10⁴ for M2 and propose to extend U31. The vapour Prandtl number is 1.0 to 2.5 over 1 to 15 MPa (T9, same head).
- ADR 0030 §3: Dittus–Boelter, Gnielinski and the bounds are `not read`; WP-HS reads a source that prints them before M1.
- ADR 0036: the M2 gate reports the fouling resistance "for both single-phase correlations (U31)".
- No source on convection in tube bundles in parallel flow was read for this record.

## Decision

1. **Correlation.** For h_c,1 and h_c,2 on the secondary side at M2: `nusselt` of `stdg::heat` with Dittus–Boelter, exponent 0.4 (the fluid is heated), multiplier 1, Nu_lam = 48/11, bounds 2300 and 10⁴, evaluated with the hydraulic diameter of the bundle channel and the velocity and properties of the phase (T9-D2). The vapour channel uses the same function.
2. **No default in the code.** `closure_options` requires the name, as ADR 0032 §1 does for every surface.
3. **U31 is extended**: "Dittus–Boelter, exponent 0.4 on the fuel rods and on the secondary side of the steam generator tubes, 0.3 on their primary side; laminar value 48/11 and bounds 2300 and 10⁴; multiplier 1". Sensitivity: Gnielinski on all surfaces together, with the friction factor of D33 for a smooth wall. The M2 gate reports the calibrated fouling resistance for both, as ADR 0036 already asks.
4. **Bundle geometry.** No pitch-to-diameter factor is applied. Nu_lam = 48/11 is the circular-tube value and matters only near zero flow; it is a declared input of the surface. Both are stated as part of U31. A bundle correlation enters by a recorded decision after its source has been read.
5. **Monotonicity check.** The check of ADR 0032 §2 (the blended Nu does not decrease with Re) is run at construction over the Prandtl range of each phase: the vapour range is computed from IF97 and `stdg::eos::transport`, not taken from the liquid default of PR #118. The result is reported.
6. **Source (D30).** The secondary side adds no new source item. The item of ADR 0030 §3, owned by WP-HS (PR #118), covers the correlation on every surface. It is on the path of M1 and of M2.

## Alternatives considered

- **Gnielinski as the baseline on the secondary side.** Rejected for the same reasons as in ADR 0032 §1; it stays the sensitivity case.
- **A bundle correlation with a pitch-to-diameter factor.** Not adopted: no source read, and the fouling resistance is calibrated.
- **A separate assumption number for the secondary side.** Rejected: one choice of correlation family, one sensitivity case.

## Consequences

- `steady-state.md` §5: the U31 row is edited as in item 3, in PR #120 or in the pull request of this record's batch, whichever the lead prefers; it is one row.
- T9 §3.2 and §9 cite this record instead of "proposal for the lead".
- PR #161: the option is named in the M2 configuration and in the tests; the check of item 5.
