# 0031. Reactor coolant pump: homologous data, D23 amendment and model conventions

Status: Accepted

Source: PLAN.md D31, PR #114

Decision authority ruling under D20 on the eight "Decisions requested" of PR #114 (WP-PUMP, issue #82). Amends ADR 0023 §3 and assumption U4.

## Context

PR #114 adds `stdg::pump`: Suter-form homologous curves stored as two Chebyshev series in c = cos θ (T6 Def. 8.1), the pump model, the shaft equation and a pump volume node. It bundles a generic homologous table and asks for eight rulings.

ADR 0023 §3 requires "a generic public set whose source specific speed is the closest available to 5,020 and whose table WP-PUMP has read", with a head characteristic that falls with flow at the operating point. It classifies the pump pressure rise as reported.

### Evidence

**E1. The table cannot be bundled.** ADR 0030, E1 to E4.

**E2. The specific speed of the INAC set is not stated and cannot be determined from the source.** The paper (read in full, ADR 0030 E3) gives no pump, no rated head, flow or speed and no reference for Tables 1 and 2. A specific speed cannot be computed from homologous ratios, which are dimensionless. It is not inferred here from the shape of the curves: no source relating shape to specific speed was read.

**E3. What the set gives at the DCD operating point.** Octant HAN, read from the PR branch: h/a² = 1.089 at v/a = 0.9 and 1.000 at 1.0. Linear interpolation at v/a = 0.917 gives 1.074, a slope of −0.89 in rated units. The head falls with flow, as ADR 0023 requires. With the rated 116.3 psi the pump pressure rise is about 125 psi; the DCD prints 110 psi, rounded to between 100 and 120 psi (ADR 0023 E1). Octant BAN gives a torque ratio of 0.995 at 0.9 and 1.000 at 1.0, so the shaft power at the operating point is within 0.5 % of the rated shaft power. These are hand evaluations of the table, not model results.

**E4. No class P quantity depends on the curve shape to first order.** ADR 0023 §3 and §4: the flow is met by the steam generator coefficient, the pump outlet and hot leg pressures follow from the pressurizer pressure and the calibrated vessel losses, and the pump pressure rise and the pressures between the hot leg and the pump are reported. The pump heat is 24.6 MW (ADR 0023 E2), about 0.6 % of the core power; a 0.5 % change of it is 0.003 % of the core power.

**E5. Verification on the PR branch.** Fit exact for trigonometric polynomials (2.8 × 10⁻¹⁶); node Jacobian against complex step ≤ 2.3 × 10⁻¹⁵; slab balance of mass and energy 1.3 × 10⁻¹⁶; fit error at the table points 6 × 10⁻³ (head) and 4 × 10⁻³ (torque) at M = 128, converging at first order because the table interpolant has a kink at every table point; second-law admissibility of T6 Prop. 8.2(b) holds for a rated efficiency in about [0.55, 0.99].

## Decision

### 1. Data source (item 1)

- The INAC 2015 table is not committed. `data/pump/veloso2015_pwr_homologous.txt` is removed from the PR and from the history of its branch.
- `data/pump/README.md` stays and contains: the citation, the INIS record, the instructions for the transcription (Table 1 and Table 2, 11 points per octant, decimal commas written as points), the file format, and the SHA-256 of the normalized file, so that a user can check a transcription.
- The reader takes a path. The application input names the file; the gate report records its provenance line and its SHA-256.
- Tests use curves generated in the repository: a trigonometric polynomial, and a synthetic eight-octant table with kinks built from a closed-form characteristic. The tests that characterize the INAC set (boundary mismatch, fit error, admissibility range) run when a path is given through a CMake cache variable and are reported as skipped otherwise.

### 2. The INAC set at M1; amendment of ADR 0023 §3 and U4

- The INAC set is accepted as the homologous shape for M1. It is the only tabulated set that the project has read.
- Its specific speed is unknown (E2). ADR 0023's criterion "closest specific speed" cannot be applied to it and is not claimed. The gate report says: generic PWR pump shape, origin and specific speed not stated by the source, not APR1400 data.
- The requirement that the head falls with flow at the operating point is met (E3).
- U4 becomes: INAC 2015 set through the rated point D1 to D3; range for the sensitivity test: the head ratio at the operating flow from 1 (flat characteristic through the rated point, the limit of a characteristic that does not rise) to 1 + 2(h − 1), with h the value of the set (1.074, so 1.000 to 1.148), and the torque ratio moved by the same factor. This replaces "a second public set, if one is available".
- If a tabulated set with a stated specific speed near 5,020 and terms that allow redistribution is read later, it replaces the INAC set by a recorded decision. A change after the M1 result is known needs that decision (ADR 0023 §11).
- The fitted curve must pass through the rated point: M is a multiple of 4, so that θ = π/4 is a sample angle of the fit, and the input report prints W_H(π/4) − 1/2 and W_B(π/4) − 1/2.

### 3. Module placement (item 2)

`stdg::pump`, a separate module that plugs into `stdg::net` through `net::NodeCondition`. `stdg::net` stays free of physics.

### 4. Star unknowns (item 3)

Nodal values at the M_t + 1 padded CGL nodes in τ, as T6 Def. 4.1(ii) requires for the conservation identity of T6 Prop. 4.2, with M_t ≥ 2N_t + 1.

### 5. Pump flow (item 4)

Q = ṁ_d/ρ_J, the discharge mass flow over the node density, with sign. The power that the head row delivers is then ρ_J g H Q exactly. In a steady state the suction and discharge mass flows are equal, so the choice affects transients only.

### 6. Torque scaling (item 5)

τ_hyd = τ_R (ρ_J/ρ_R) r² W_B. The head in metres does not scale with density. ρ_R is the density at which the rated torque is stated. For the APR1400 the rated torque is not published: τ_R = ρ_R g H_R Q_R/(η_R ω_R), with ρ_R the DCD inlet density and η_R the assumption U5.

### 7. Friction torque (item 6)

f₁a + f₂a|a|, with both coefficients inputs and no default other than zero. Friction torque is a bearing and seal loss and is not deposited in the fluid; the fluid receives τ_hyd ω. At M1 and M2 the speed is prescribed at the published value, so the friction torque does not enter. A Chebyshev series in a replaces the form when data require it.

### 8. Fit degree (item 7)

M is an input without a library default. The run-time curve is the stored Chebyshev series; the linear interpolation between table points is preprocessing. At input the code reports the maximum deviation at the table points, the head and torque ratios and their slopes at the operating point for M and for 2M, and the rated-point residuals of §2. No threshold is applied to any of them (D16).

### 9. Admissibility (item 8)

The second-law condition of T6 Prop. 8.2(b) is evaluated at input and reported with its minimum and the angle where it occurs, and again in the run log. It does not reject (D16, D19). For the APR1400 the gate report states whether U5 and its range lie inside the admissible interval of the set.

## Alternatives considered

- **Bundle the table.** Rejected in ADR 0030.
- **No pump shape until a set with a known specific speed is found.** Rejected: M1 would wait for data that may not exist in public, although no predicted quantity depends on the shape (E4).
- **A closed-form characteristic invented for the purpose** (for example a parabola through the rated point). Rejected for the plant model: it has no source. Accepted for tests.
- **Rescale the set so that the pump pressure rise is 110 psi.** Rejected by ADR 0023 (the model would leave the rated point).
- **Pump flow from the suction mass flow or the mean.** Rejected: the power identity at the discharge would hold only in steady state.
- **A library default for M.** Rejected: a number without derivation; the convergence is first order and the user must see the error.

## Consequences

- PR #114 changes: remove the data file and rewrite the branch history without it; synthetic table and optional user-file tests; README of `data/pump/` as in §1; M multiple of 4 and the input report of §2 and §8; friction torque defaults zero; documentation states §5 to §7.
- `app/apr1400/validation/steady-state.md` §5: U4 is amended (this PR).
- The pump pressure rise will be reported near 125 psi against the DCD's 110 psi, and the steam generator coefficient absorbs about 15 psi more than the DCD loss budget. Both are expected (ADR 0023) and are stated in the gate report.
- The requests of PR #114 to #67 (face hook for the port flux at the padded τ nodes and its derivative) and to #68 (pump node input) stand as stated there; they are implementation, not decisions.
