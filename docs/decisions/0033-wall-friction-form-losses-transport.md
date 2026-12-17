# 0033. Single-phase wall friction, form losses and water transport properties

Status: Accepted

Source: PLAN.md D33, PR #119

Decision authority ruling under D20 on the five "Decisions requested" of PR #119 (WP-FRIC, issue #85).

## Context

PR #119 adds the Darcy friction factor in the form φ(Re) = f·Re, form losses in an element and at a face, the volume-source kernels with exact tangents, and `stdg::eos::transport` (IAPWS R12-08 viscosity and R15-11 conductivity with Chebyshev surrogates).

### Evidence

**E1. Friction factor.** PR #119: Churchill 1977 as published is up to 1.7 % from Colebrook for smooth pipes at Re ≥ 4000 and 1.5 % at Re = 10⁸; the reactor coolant legs are at Re of 10⁷ to 10⁸. The Churchill interpolation with the exact Colebrook solution as turbulent asymptote is within 5 × 10⁻¹⁰ of Colebrook for Re ≥ 10⁴ and 9 × 10⁻⁴ for Re ≥ 4000. φ(0) = 64 exactly, φ′(0) = 0, the wall force is linear in u at rest. The Colebrook solver agrees with a 50-digit table to 6.7 × 10⁻¹⁶ and has no tolerance.

**E2. Form losses.** Element loss density and face loss with the stationary-wave correction both give Kρu²/2 to O(M²): 4.1 × 10⁻⁶ and 6.9 × 10⁻⁷ at M² = 2.5 × 10⁻⁶. Without the correction the face loss is off by O(M) (T6 Num. 2.4). Entropy production is non-negative in 2000 random states. Hydrostatic rest is unchanged bitwise.

**E3. Transport surrogates.** Degrees 32 × 7 and 32 × 6 reproduce the IAPWS background terms to 2.8 × 10⁻¹⁴ and 3.7 × 10⁻¹⁴; the terms are exact polynomials in ρ. The verification tables of both releases are met to the printed digits.

**E4. Colebrook constant.** PR #119: Colebrook 1939 was not read; the source that was read (Benavides-Muñoz, Water 16 (2024) 2328, Eq. (8)) prints 3.71; the code uses 3.7. In the fully rough limit 1/√f = 2 log₁₀(c·D/ε), so a change of c from 3.7 to 3.71 changes 1/√f by 0.0023, which is 6 × 10⁻⁴ of f at f = 0.016. The roughness itself is assumption U2 with a range of 0 to 0.1 mm.

**E5. Where the losses sit at M1.** ADR 0023 §2: C1 at the inlet nozzle to downcomer junction, C2 at the core inlet, C3 distributed over the active length, C4 at the outlet nozzle junction, the steam generator coefficient half at the tube inlet and half at the tube outlet, the bypass as one form loss. T8 §8 treats the calibrated coefficients as unknowns of a bordered system.

## Decision

### 1. Friction correlation (item 1)

`churchill_colebrook` is the default: Churchill's interpolation between the laminar, transitional and turbulent branches with the exact Colebrook solution as the turbulent asymptote. `churchill_1977` stays selectable, as printed in the source that was read. The two-phase wall friction of T9-D7 uses the same function; T9 Def. 4.1 refers to this default.

### 2. Placement of form losses (item 2)

- Element loss density for losses that are distributed over a length (C3, spacer grids as a smeared loss).
- Face loss with the stationary-wave correction for a component at an element boundary inside a pipe (C2, the tube inlet and outlet halves of the steam generator coefficient where they lie inside a pipe).
- Node row (M) of T6 for a loss at a junction (C1, C4, the bypass).
- Every loss coefficient is given with its reference area in the input. The kernels expose the exact derivative of the residual with respect to K, because the calibrated coefficients are unknowns of the steady solve (E5).

### 3. Transport properties (item 3)

Chebyshev surrogates of ln μ and ln(λ₀λ₁) in (T*/T, ρ/ρ*), with λ₂ evaluated pointwise from EOS outputs. `stdg::eos::transport` is the only place for water transport properties. The unification with PR #118, the templated λ₂ and the measurement at the range boundaries of R15-11 Eq. (25) are ruled in ADR 0032 §7 and apply to this PR.

### 4. Laminar constant (item 4)

64 at M1 and M2. A per-pipe constant is added with the natural-circulation work, when a flow near zero in a non-circular channel is first computed; φ(0) = C keeps every smoothness property of E1.

### 5. Colebrook constant (item 5)

3.71, the value printed in the source that was read (ADR 0030 §2.3). The constant is a named constant of the friction header with that citation. `tools/friction/colebrook_table.py` and the reference table are regenerated. If Colebrook 1939 is read and prints 3.7, the constant is changed by the work package that read it, without a new decision. The constants of `churchill_1977` are not changed: they are Churchill's own, as printed in the same source, Eqs. (12)–(14).

## Alternatives considered

- **Churchill 1977 as the default.** Rejected: 1.5 % at the Reynolds numbers of the legs, against a 1 % target, for no gain.
- **Colebrook with a separate laminar blend.** Rejected: needs a blending range without derivation.
- **Two-port nodes for every internal loss.** Rejected: a node per spacer grid adds unknowns and gives the same loss (E2).
- **IAPWS formulas at run time.** Rejected: D15, and the surrogates are at round-off.
- **Surrogates in (ρ, e) on the EOS patches.** Rejected: they would depend on the open choice between candidates (A) and (B).
- **Keep 3.7 until the original is checked** (PR recommendation). Rejected: it would leave a constant from an unread source on the M1 path while a read source gives another value. The difference is far below the roughness assumption either way (E4).

## Consequences

- PR #119 changes before merge: the constant 3.71 with regenerated table and tests; the derivative with respect to K; the reference area in the form-loss input; the templated λ₂ taken over from PR #118; the measurement of ADR 0032 §7.
- PR #119 merges before PR #118.
- The slab-level null transient with friction waits for #67, as PR #119 states.
