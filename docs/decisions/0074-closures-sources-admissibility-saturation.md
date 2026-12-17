# 0074. WP-CLOS: source status of two constants, admissibility of the closures, the saturation pair, and the friction factor

Status: Accepted

Source: issue #92 (WP-CLOS decision requests 2 to 5), PR #161, PR #120 at `a0f5258` §7.5, ADR 0019, ADR 0030 §2, ADR 0033, ADR 0052, ADR 0053, ADR 0062

Summary: **The closures use the shared status type and reject only where a formula is undefined; outside a printed data range they return a value and report `extended`.** The Davis–Anderson δ and the Ranz–Marshall limit are no longer blockers once PR #120 is merged with its §7.5: each was read in a secondary source that prints it, and the reviewer of PR #120 confirms the two equations when confirming the fix. The contact angle of 90° is a declared input. The saturation temperature of the two-pressure pair is an input of the kernels now; at the slab hookup it is a Newton iteration with a counted bound or an offline surrogate, chosen there with cost and error figures. The friction factor is the D33 default. ADR 0074.

## Context

- ADR 0019: a state is inadmissible if and only if an exact condition fails; reported indicators never reject; one status type with the values `in_table`, `extended`, `invalid`. ADR 0062: `status` is the admissibility function. The ruling on #92 of 2026-12-17 (ADR 0052): a closure never throws in the frame path and returns a value and a status outside its range of validity.
- PR #161 proposes: `invalid` for a non-finite input; α_k, ρ_k, T_k, μ_k, λ_k, c_p,k or T_w ≤ 0; ρ_1 ≤ ρ_2; h_fg ≤ 0; h_2s − h_1 ≤ 0; p_2 ≤ 0 or p_2 ≥ p_c for Gorenflo. `extended` when the printed data range of the active law is exceeded (Jens–Lottes, 85 to 2500 psia). Reported only: pressure outside the 1 to 15 MPa checked in T9, T_w < T_s with vapour present, α_k < α_min.
- PR #161 lists the Davis–Anderson δ and the Ranz–Marshall Nu_ext as `not read` against T9 at `dc8b634`. T9 at `a0f5258` §7.5 states: δ read as printed in Forrest et al., OSTI 1259849, eq. (17), general form with (1 + cos θ), θ = 90° used; the limits 2 and 0.6 Re^(1/2) Pr^(1/3) and d = 2ℓ_La read as printed in INL/EXT-17-41653 eqs. (141), (144); Nu_int = 2π²/3 derived in the chapter. The decision authority did not open either document.
- ADR 0053 §2: a closure with an implicit equation is replaced offline by a Chebyshev surrogate with a reported error or keeps a counted bound with a defined result at the bound.

## Decision

1. **Sources (request 2).** After PR #120 is merged, `closures::d30_items()` and `docs/closures.md` take the status of each item from T9 §7.5 and cite the source named there as "as printed in". δ and Nu_ext are then `read (secondary)`. What remains `not read` on the M2 path is the single-phase correlation (ADR 0073 §6); Thom is a labelled comparison (ADR 0076).
   - The confirmation of the fix of PR #120 includes opening the two documents and checking the cited equations against T9 Def. 3.3 and Def. 5.3. If one cannot be confirmed, its item stays `not read`.
   - The contact angle θ is a named input of the onset model with no library default; the M2 configuration sets 90° and the gate report states it as an assumption with the size of δ.
2. **Admissibility (request 3).** Accepted with these rules:
   - The closures return the shared status type of ADR 0019 §2. No new enum.
   - `invalid` is returned exactly when an evaluated formula is undefined or an input is not finite. The proposed list is accepted on that ground: each condition is a non-positive argument of a root, a power or a logarithm, a zero or negative denominator, or the pole of the Gorenflo pressure factor at p_c. A condition applies only to the laws that are selected (the Gorenflo range only when Gorenflo is the boiling law).
   - `extended`: a printed data range of the selected law is exceeded. The value is still returned. Gorenflo has no printed pressure range in the source that was read; that is stated, and nothing is invented.
   - Reported only: as proposed.
   - `evaluate` does not throw. Option validation throws at construction, outside a frame.
   - An `invalid` closure makes the residual `inadmissible`, a recoverable failure (ADR 0019 §1).
3. **Saturation pair (request 4).** Accepted: the kernels take the saturation point with its derivatives as an input. At the slab hookup T_s(p_1, p_2) of the runtime surrogate is either a Newton iteration on g_1 = g_2 with a counted bound, a start value from the one-pressure saturation line, the result `invalid` at the bound and reported iteration counts, or a bivariate Chebyshev surrogate built offline with its error reported (D15). The hookup pull request reports cost and error of both and proposes one in its design brief.
4. **Friction factor (request 5).** `churchill_colebrook` (D33) is the default and the factor of T9-D7. The φ²_lo table of T9 is regenerated with it in the regeneration of ADR 0075, and the test then reproduces the table with the default; `churchill_1977` stays selectable.
5. **Cost.** PR #161 reports the time per call and per derivative evaluation of `evaluate`, as the ruling on #92 of 2026-12-17 asks.

## Alternatives considered

- **Reject outside every data range.** Excluded by ADR 0019 and by the robustness requirement.
- **Clamp inputs to the valid range instead of `invalid`.** Rejected: a clamp changes the equations without a status and has a kink.
- **Keep δ and Nu_ext `not read` until a primary source is read.** Rejected: ADR 0030 §2 accepts a secondary that prints the formula.

## Consequences

- PR #161: items 1, 2, 4 and 5 in its fix round after PR #120 is merged; item 3 is the hookup follow-up.
- PR #120: the confirmation of item 1.
