# 0038. Water thermal conductivity: the jumps of IAPWS R15-11 Eq. (25) at its density-range boundaries are kept

Status: Accepted

Decision authority ruling under D20 on the question that ADR 0032 §7 reserved and PR #119 (WP-FRIC, issue #85) put with its measurement. Follow-up to D33 (ADR 0033 §3).

## Context

`stdg::eos::transport` evaluates the thermal conductivity as λ = λ₀λ₁ + λ₂ (R15-11 Eq. (15)). The critical enhancement λ₂ needs ζ at the reference temperature T_R = 1.5 T_c. For industrial use the release replaces that EOS evaluation by Eq. (25), 1/ζ(T_R, ρ̄) = Σ A_ij ρ̄^i, with one coefficient column of Table 6 for each of five density ranges (Eq. (26)). The pieces are separate fits and do not join. ADR 0032 §7 ordered the jumps to be measured and forbade a smoothing before a ruling.

### Evidence

**E1. The release was read for this decision** (IAPWS R15-11, September 2011, 15 pages, from iapws.org on 2026-12-17). Eq. (26) defines the ranges as ρ̄ ≤ 0.310559006; 0.310559006 < ρ̄ ≤ 0.776397516; 0.776397516 < ρ̄ ≤ 1.242236025; 1.242236025 < ρ̄ ≤ 1.863354037; 1.863354037 < ρ̄. With ρ* = 322 kg/m³ the boundaries are 100, 250, 400 and 600 kg/m³, and a boundary density belongs to the lower range. §3.3 states that the deviation caused by the industrial inputs and by "the approximation for the compressibility at the reference temperature T_R" is much smaller than the uncertainty of the correlation itself, "except for a small region near the critical point". §2.5: along the saturation line the formulation agrees with the recommended liquid values to within their uncertainty of 0.7 %; the other uncertainties are given in Figure 1, which was not transcribed. The release does not mention the discontinuity and prescribes no blending.

**E2. Liquid side, measured in PR #119** (`zeta_range_boundary_jumps`, both pieces at the same state, IF97 inputs, 273.15 to 650 K in steps of 0.05 K) and reproduced for this decision with `evidence/0038_eq25_jumps.cpp`:

| Boundary [kg/m³] | Liquid states on it | max \|Δλ\|/λ | max \|Δ∂_ρλ\|/\|∂_ρλ\| | max \|Δ∂_Tλ\|/\|∂_Tλ\| |
|---|---|---|---|---|
| 100, 250 | none | | | |
| 400 | 646.05–650 K | 2.7 × 10⁻⁶ | 7.3 × 10⁻⁵ | 3.4 × 10⁻⁶ |
| 600 | 616.35–650 K | 4.7 × 10⁻⁶ | 8.0 × 10⁻⁵ | 1.8 × 10⁻⁴ (PR #119); 1.5 × 10⁻⁴ (re-run) |

The re-run reproduces the other five figures to the printed digits. The difference in the last cell was not traced; it does not change the ruling.

**E3. Vapour side, measured for this decision** (same script, vapour and low-density supercritical states, 617 to 800 K, IF97 region 2 or 3 as confirmed by a p–T evaluation). ADR 0032 §7 asked for liquid states only, so PR #119 has no figures here.

| Boundary [kg/m³] | States on it | max \|Δλ\|/λ | max ρ\|Δ∂_ρλ\|/λ | max T\|Δ∂_Tλ\|/λ |
|---|---|---|---|---|
| 100 | 617.00–800 K | 3.3 × 10⁻⁵ (at 661.6 K) | 2.1 × 10⁻⁴ | 3.3 × 10⁻⁴ |
| 250 | 646.20–800 K | 1.0 × 10⁻⁶ | 1.0 × 10⁻³ | 1.2 × 10⁻⁵ |

The derivative jumps are scaled by λ/ρ and λ/T here, because ∂_Tλ passes through zero on this side and the ratio to the derivative itself is not meaningful (it reaches 0.6). On the liquid side the same scaling gives at most 7.8 × 10⁻⁵ and 1.8 × 10⁻⁴.

**E4. Where the plant states lie** (IF97, same script). At the system pressure 15.513 MPa the liquid density is 752.1 kg/m³ at 560 K, 669.8 at 597 K, 628.3 at 610 K and 603.7 at 616 K. Saturation at 618.01 K (the pressurizer state of D35): ρ′ = 594.1, ρ″ = 102.07 kg/m³. So:

- the liquid of the loop, 560 to 597 K, is in range 4 only, 70 kg/m³ and more from a boundary;
- the pressurizer and surge-line liquid lies within 1 % of the 600 kg/m³ boundary and crosses it when subcooled by about 2 K;
- the pressurizer steam lies 2 % above the 100 kg/m³ boundary; steam at 15.512 MPa and 619.15 K, 1.1 K superheated, is on it. There λ₂ is 18 % of λ and the jump is 2.3 × 10⁻⁵ of λ;
- the secondary side (steam dome at 6.895 MPa, F4) is far from every boundary.

**E5. Size against the tolerances.** KINSOL accepts a slab when the scaled residual is below u^(1/3) = 6.06 × 10⁻⁶ (D16), with the scale S = max(B, 100 γ_n T/u^(1/3)) (D17); the accepted algebraic error is of the order of u^(1/3) times the change over the slab (D29). A Dittus–Boelter coefficient scales as λ^0.6 or λ^0.7 (Prandtl exponent 0.4 or 0.3), so the wall heat flux jumps by at most 0.7 × 4.7 × 10⁻⁶ = 3.3 × 10⁻⁶ of itself at 600 kg/m³ and by 0.7 × 3.3 × 10⁻⁵ = 2.3 × 10⁻⁵ at 100 kg/m³. The first is below u^(1/3) relative to the heat-flux term, the second is four times above it. Both jumps of λ are more than 400 times below the 1 % of D21, and the liquid-side jump is more than 1000 times below the 0.7 % of E1.

## Decision

### 1. The jumps are kept

`critical_enhancement` evaluates Eq. (25) as the release prints it, with the ranges of Eq. (26) as half-open intervals (a boundary density belongs to the lower range) and no blending. Derivatives are exact on the active piece.

Reasons:

- **Nothing that is claimed can see them.** The largest jump is 3.3 × 10⁻⁵ of λ (E3), against 1 % (D21) and against the uncertainty of the formulation itself (E1). No class P quantity depends on a state at a boundary at M1; at M2 only the pressurizer is near one (E4).
- **A smoothing needs a number that nobody can derive.** A blend has a width. The release gives none, so the width would be a chosen constant in a library default, which D16 excludes, and the code would no longer be the standard it cites. Conformance could then be shown only away from the boundaries.
- **The code stays checkable against the release.** Tables 7 to 9 of the release are met to the printed digits (ADR 0033 E3).
- **Newton's method is not endangered by a jump of this size; it is limited by it in a known and rare way.** The residual is continuous on each side with its exact Jacobian. Three cases:
  1. *No node crosses a boundary between the iterates.* Nothing changes. This is every state of M1, and every state of M2 except the pressurizer.
  2. *A node crosses during the iteration and the root has that node clearly on one side.* The residual jumps once, by at most the figures of E5 times the heat-flux term, the line search sees a step of that size, and the iteration continues on the side of the root.
  3. *The root has a node on the boundary within the width of the jump:* the root on the lower piece has the node above the boundary, and the root on the upper piece has it below. No root exists. The set of such states has a relative width in the node density of the order of the jump times the sensitivity of that density to λ, so at most a few 10⁻⁵. KINSOL then does not converge, or the steady state is `not_certified` (D24 §6). Both are reported, defined outcomes; a transient slab goes to the recovery of D24 §3.
- A converged or certified state is therefore exactly a root of the equations with the standard's λ. Case 3 costs a rare reported failure, not a wrong result.

### 2. What is reported

- `stdg::eos::transport` returns the index j of the range that was used, next to λ.
- The failure report of a slab or steady solve that did not converge or was not certified states whether a node changed its range index between the last two iterates. This is an exact condition; it is information and not a rejection (D16).
- The M1 and M2 gate reports state the set of range indices of the evaluated states of each phase. For M1 the expected set is {4} for the liquid.

### 3. Order tests

A solution that crosses a boundary in space or time is not smooth in λ. A test that asserts or reports a design order with heat transfer states that its states stay inside one range, or that a boundary is crossed; in the second case the observed order is reported and is not gate evidence for the design order.

### 4. The vapour-side measurement becomes part of the test

`zeta_range_boundary_jumps` in PR #119 is extended to the vapour side with the state selection of E3, and `docs/friction.md` §7.1 gets the second table. This is a report, as before; nothing is asserted on the sizes.

### 5. When this is decided again

- If a failure of case 3 is observed in a gate run or a DCD comparison, with the report of §2 as evidence.
- Before a claim is made on a transient in which a heated or cooled surface sees states that stay near a boundary (near-critical conditions), or if a class P quantity is found to depend on the conductivity of the pressurizer steam.

The candidate then is not a blend but a single smooth function: ζ(T_R, ρ) from the equation of state that the scientific formulation uses (R15-11 Eq. (24) with IAPWS-95), stored as one Chebyshev series in ρ̄ (D15). It needs IAPWS-95 at one temperature, which the repository does not have, and it is a deviation from the industrial formulation that would be recorded.

## Alternatives considered

- **Blend the pieces over a declared density width** (for example with the C³ smoothstep of D32). Rejected: the width has no source (Decision 1). The transition bounds of D32 are declared model inputs of a correlation that has no standard form across the transition; here a standard exists and is exact about what to evaluate.
- **Shift each piece by a constant so that the values agree at the boundaries.** Rejected: it changes ζ inside every range, the check values of the release are no longer met, and the derivatives still jump.
- **One Chebyshev fit over all five pieces.** Rejected: a polynomial fit of a discontinuous function converges slowly and oscillates near the jumps; its error would be of the size of the jump everywhere.
- **The scientific formulation now** (ζ(T_R, ρ) from IAPWS-95). Not adopted: no evidence of a need (Decision 1), and a second equation of state would enter the repository for one function. It is the candidate of Decision 5.
- **Drop λ₂.** Rejected in ADR 0032 §7: PR #118 states that it is 0.8 to 1.4 % of λ in the loop liquid (ADR 0032 E7), which is not small against a 1 % target.
- **Reject a slab in which a node lies near a boundary.** Rejected: "near" is a tolerance, and the state is valid.

## Consequences

- PR #119: no change to `critical_enhancement`. Added before or after merge at the lead's choice: the range index in the return value (Decision 2), the vapour-side rows (Decision 4), a sentence in `docs/friction.md` §7.1 that cites this record in place of "reported to the decision authority".
- WP-HS (PR #118) and WP-HSI (#130) use the function as it is. Their order tests follow Decision 3.
- WP-SS (#88) and `march()`: the failure report of Decision 2.
- WP-S1 (#89), WP-S2 (#95): the gate reports list the range indices (Decision 2).
- ADR 0032 §7 and ADR 0033 §3 are unchanged; the reserved question is closed by this record.
