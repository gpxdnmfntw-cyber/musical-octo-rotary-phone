# 0091. Certificate test (a) on the replaced rows of a stagnant branch: a first-order bound from the solved system, not γ_n; δ/σ̃_min at M1; the long offline run

Status: Accepted

Source: PR #153 (WP-S1, head `34d283f`, section "P4 status" of its description), ADR 0070 §2 to §6, ADR 0082, ADR 0086, ADR 0089 §3, §4 and §9, ADR 0088 §6, ADR 0053 §2, ADR 0024 §6, ADR 0016, T8 Prop. 3.4 and Prop. 4.1(a), `NetworkSteady::certify` in `include/stdg/steady/network_steady.hpp` at `34d283f`

Summary: **The failure of test (a) at the M1 state of PR #153 is not a defect of the declared temperatures, of the replaced rows or of the model. Test (a) of ADR 0082 keeps the bound 1 on every row that is not replaced; on a replaced row i it becomes s_i ≤ b_i with b_i = 1 + (γ_n/γ_n,u) Σ_j |y_ij| (1 + s_j), where y_i solves Ĵᵀ y_i = ĵ_iᵀ, Ĵ is the D17-scaled Jacobian of the solved system, ĵ_i the scaled row i of the unmodified Jacobian and s_j the scaled residuals of the solved system; b_i γ_n,u ≥ 1 or no regular rank verdict means the bound is not available and the test fails.** The bound is the first-order image, in the unmodified row, of the residual the solved system is allowed to keep; it is derived and has no constant. Measured for this record on the stand-in run: the residual 348 sits only in the five energy rows of the SURGE element at JSURGE; SURGE carries 0.042 kg/s, the sum of the mass-row defects of the loop, each below its bound, and that flow meets the declared 21 K jump. A row at rest with a heat source, or a flow that the solved residual does not explain, still fails. Library change in `NetworkSteady::certify`, owner WP-SS (new item SS-CERT, risk R2); PR #153 changes no declared value and no library header, and reports the new figures. δ/σ̃_min = 2.2e-2 against the reported target 1e-2 is accepted as reported: B already uses σ̃_min − δ. A stage 1 and certify run of more than 100 minutes is admissible offline and does not wait for WP-EOS2; the cost split is measured first, the run is restartable and is never a hosted CI test. ADR 0091.

## Context

### Reported by PR #153 (head `34d283f`)

Real APR1400 M1 topology, closed-form stiffened-gas stand-in EOS, K = 0, H = 7.54 kW/m²K, n = 2351, KINSOL defaults. The author labels it topology evidence, not gate evidence.

- Stage 1 certified: 74 pseudo steps, 147 Newton iterations, 450 residuals, 77 s; one residual 0.03 s.
- (a) not certified, scaled residual 348. (b) certified, 0.51. (c) regular: σ̃_min 2.089e-6, σ̃_max 0.805, δ 4.63e-8, δ/σ̃_min 2.2e-2, γ_n 1.34e-11; rank time about 33 s for both systems. (d) B = 1.07e-3: SURGE max |u| 1.2e-3 m/s (bound velocity 1.11 m/s), UHP/UH 4.2e-10 m/s (1.09 m/s); smallest max |u| of an undeclared pipe 9.08 m/s (CORE). As drawn: deficient, σ̃_min 2e-19.
- Trial table EOS (candidate (B)) after J1: one residual 2.4 s. Stage 1 and certify estimated above 100 minutes, not run. With the stand-in, 64 of the 77 s were not residual evaluations.

### Run for this record

`apr1400_m1_probe` of `34d283f` with a diagnostic added (`evidence/0091_m1_test_a_rows.patch`, output in `evidence/0091_m1_test_a_rows_output.txt`; GCC 13.3, RelWithDebInfo, same arguments as above). Stage 1 reproduced the reported counts. At the stage 1 state:

1. **Where the residual of (a) is.** Largest scaled unmodified residual per group of rows:

   | Rows | max s |
   |---|---|
   | all rows that are not replaced | 0.486 (equal to the solved system) |
   | SURGE, element 0 (at JSURGE), energy rows 0 to 4 | 337, −285, 317, −275, 348 |
   | SURGE, elements 1 to 5, energy rows | at most 1.2e-2 |
   | UHP, energy rows | at most 4.4e-4 |
   | UH, node energy row | 4.4e-4 |

2. **SURGE carries a flow.** The momentum coefficient q₁ of SURGE is uniform, 4.15e-2 to 4.22e-2 kg/s, from JSURGE to the reservoir. The loop flow is 23 365 kg/s in HL2; the ratio is 1.8e-6. UHP: 2e-7 kg/s.
3. **Where the flow comes from.** The 168 T₀ mass rows of the solved system (155 elements, 13 nodes) all pass, largest s 0.486. Outside the declared branches the sum of the defects has the same sign in every pipe and node and is 0.40 to 0.47 of the sum of the bounds γ_n T_i there. Over all pipes the sum is 6.9e-2 in row units against 0.157 for the bounds; over the nodes 1.7e-4 against 3.7e-4. The scheme is conservative, so at an exact root of the solved system the mass flux through SURGE, the only opening of the loop, is zero, and at a computed state it is the sum of the mass-row defects of the loop. The measured flow is of that size. The factor between row units and kg/s was not worked out.
4. **Why it shows in these five rows.** HL2A arrives at JSURGE with 596.82 K; SURGE is held at 618.01 K. The inflow at the SURGE port carries the node enthalpy into an element at the declared temperature. γ_n T_i of energy row 0 of that element is 11.0 in row units (T_i = 8.26e11); 348 of these is 3.8e3, the order of 0.042 kg/s times the enthalpy difference over 21 K. The other SURGE elements see the same flow without a jump and stay below 1.2e-2. UHP hangs on UP at a temperature close to its declared one and carries 2e-7 kg/s.
5. **Setting q₁ to zero in the declared pipes** is not a rest state of the discrete system: the mass and momentum rows next to the branch then fail (331) and the SURGE energy rows stay at 261. It is not a usable test.

Not computed for this record: the bound b_i of the decision below at this state.

### What the earlier records say

- T8 Prop. 3.4 and ADR 0070: the temperature of a branch without throughflow is not determined by the steady equations; a declared temperature is a class I input. A temperature jump at a port with u\* = 0 is a contact at rest and an exact steady solution.
- ADR 0070 §4: the certificate "is evaluated on the unmodified steady residual of the whole network, replaced rows included: at rest the energy rows of a stagnant branch vanish, and the certificate shows it or the state is `not_certified`".
- ADR 0082 §1(a): "the certificate test of ADR 0024 §6 on the unmodified residual". Its test case (n = 168, σ_min 1.2e-4, no temperature jump with flow) passed (a) at the bound 1. ADR 0082, alternatives: "γ_n T_i bounds the rounding of a residual row. An unknown is known to that over σ_min." §7 holds the row-wise bound γ_n Σ_i |(Ĵ⁻¹)_ki| (1 + s_i) as the refinement of B.
- ADR 0089 §9: δ/σ̃_min at most 1e-2 is a target, reported and never asserted; "If a target is missed, PR #153 posts the figures of §5 and the question returns here before anything else is changed."
- ADR 0088 §6.2: gate M1 "does not wait for WP-EOS2 or J2: the M1 solve is offline …, and an offline solve may iterate as long as it is counted and certified." ADR 0053 §2: steady state, rank check and certificate are offline.

## Decision

### 1. What the failure is

1. It is not a defect. The declared state at rest satisfies the unmodified equations: with zero flow the energy rows of SURGE and UHP vanish whatever the temperature of the node they hang on. The computed state is not at rest by 0.042 kg/s, and test (d) certifies that this is within the rounding distance of rest (1.1e-3 of its bound).
2. Tests (a) and (d) of ADR 0082 are inconsistent on a replaced row. (d) allows the branch flow that the solved system leaves undetermined. (a) at the bound 1 on a row that the solve does not drive allows only the flow that keeps that row below γ_n T_i, here about 1.2e-4 kg/s. No solve that stops at the certificate bound of the solved rows can deliver that: the flow is the sum of about 160 row defects that each pass. This is the case that ADR 0082 rejected for the velocity ("γ_n · U"), met again on a row.
3. Therefore none of these is changed:
   - the declared temperatures (U34 at the reservoir temperature, U35 at A5). Setting a declared temperature to the temperature of the adjacent node is rejected: SURGE has the reservoir at one end and JSURGE at the other, so one end always has a jump; and a class I input would become a function of the solution;
   - the replaced rows and their form (ADR 0070 §3, ADR 0086);
   - the model of `primary.net`. A branch with its own energy balance is the as-drawn system, which is rank deficient.

### 2. Test (a) from now on

Notation: G the residual and Ĵ = T⁻¹ J U the D17-scaled Jacobian of the solved system at w, s_j = |G_j|/(γ_n T_j); G_u, J_u, T_u, γ_n,u the same for the unmodified system; R the set of replaced rows.

1. **Rows outside R.** s_u,i ≤ 1, as before. These rows are the same in both systems.
2. **Rows in R.** s_u,i ≤ b_i with
   - ĵ_i = row i of T_u⁻¹ J_u U, with the column magnitudes U of the solved system;
   - y_i the solution of Ĵᵀ y_i = ĵ_iᵀ, from the LU factors that test (c) already has;
   - b_i = 1 + (γ_n/γ_n,u) Σ_j |y_ij| (1 + s_j).
3. **Where it comes from.** Let w\* be the exact root of the solved system next to w. As in ADR 0082 §4, the scaled residual of the solved system in exact arithmetic is at most (1 + s_j) γ_n in row j, so to first order U⁻¹(w − w\*) = Ĵ⁻¹ r with |r_j| ≤ (1 + s_j) γ_n. If the unmodified row i vanishes at w\*, its exact value at w is ĵ_i Ĵ⁻¹ r = y_iᵀ r to first order, and its computed value differs from that by at most γ_n,u. This gives item 2. y_i expresses the unmodified row through the rows that are solved; no norm estimate and no σ_min enters, and the column scaling drops out.
4. **What it assumes, and what therefore still fails.** The exact root of the solved system is at rest in the declared branches, and the unmodified rows of R vanish there (ADR 0070 §4, ADR 0082 §4). If they do not, the residual is not explained by the residual of the solved system and the row exceeds b_i. That is the intended result for: a heat or work source in a declared branch; a throughflow that the equations require; a discretization that leaves a truncation-size flow in a branch with a temperature jump.
5. **Bound not available.** If test (c) is not `regular` (ADR 0089 §4), or some b_i is not finite, or b_i γ_n,u ≥ 1, test (a) fails. b_i γ_n,u ≥ 1 means that the bound exceeds the row magnitude; this is not a chosen threshold (ADR 0016, ADR 0082 §6).
6. **How it is evaluated.** One residual evaluation of the unmodified system and the rows of R of its Jacobian. The probe solve of the unmodified system (ADR 0082 §2) no longer decides (a): KINSOL's stopping test knows one bound for all rows. Whether it is still run for the figures it reports (multipliers, pivots) is left to SS-CERT. `certify` still does not change w.
7. **The estimate is not the bound of record.** With unit absolute row sums (T8 Prop. 4.1(a)), b_i ≤ 1 + √n (1 + s)/(σ̃_min − δ). At this state that is 3.6e7, which is 4e8 in the row units of item 4 of the context; if a row unit is one watt, as that item suggests, a tenth of the core power. It would pass a source that matters. It is reported next to b_i and judged by nothing.
8. ADR 0070 §4 and ADR 0082 §1(a) and §2 are read with this record. Tests (b), (c) and (d) are unchanged.

### 3. Reported

In `NetworkCertificate` and in the gate report, per declared branch: the largest s_u,i over its replaced rows, the b_i of that row, their ratio, and the largest ratio s_u,i/b_i with its row; the estimate of §2.7; the mass flow of the branch in kg/s; for each port of the branch the temperature on both sides; the product of the mass flow and the enthalpy difference at the port in W, next to the core power. The W figure is information: the class P quantities of the gate are computed at this state and already contain it.

### 4. Owners

| Item | Content | Owner | Risk | Before |
|---|---|---|---|---|
| SS-CERT | §2 and §3 in `NetworkSteady::certify`, `docs/steady.md` §10, tests | WP-SS (new issue, chain of #168) | R2 | the next certify run of PR #153 |
| PR #153 | rerun certify on the stand-in after SS-CERT and post the figures of §3; the per-row table of the context in the probe output | WP-S1 | as the PR | P6 |

Tests of SS-CERT in `test_network_steady`:
- the existing stagnant-branch case still passes, and its replaced rows pass at b_i;
- a declared stagnant pipe with a wall heat source is `not_certified` by test (a) alone;
- a branch declared at a temperature different from its node, at a state that passes (b) with a mass-row defect below its bound, is certified, and the ratio s_u,i/b_i is reported.

The risk is R2 because a certificate criterion changes. It is offline code (ADR 0053) and no frame path reads it.

If at the M1 state a replaced row exceeds b_i, nothing is tuned: the row, y_i with its largest entries and the figures of §3 return to the decision authority.

### 5. Null transient

ADR 0070 §4 runs the unmodified transient model from the certified state. The 0.042 kg/s into an element held 21 K above its node is a transient of that model. Its criterion is not changed by this record. If the null transient of the M1 state fails and the failure is located in a declared branch, it returns to the decision authority with the figures of §3.

### 6. δ/σ̃_min = 2.2e-2

1. Accepted as reported. The target of ADR 0089 §9 is not a test. The verdict and B use σ̃_min − δ = 2.04e-6: B is 2.3 % larger than with δ = 0, on the safe side. The verdict `regular` holds by five orders of magnitude (2.04e-6 against γ_n (σ̃_max + δ) = 1.1e-11). The time target is met (33 s for two systems against 5 minutes each).
2. No action. No refinement run is asked for, and δ is not re-derived to meet the target.
3. The miss comes back only if a test of ADR 0082 or of §2 fails at a gate model and would pass with δ = 0. Until then the figure is posted with each rank report, as ADR 0089 §5 says.

### 7. The offline run with a table EOS

1. **Admissible.** A stage 1 and certify run of more than 100 minutes is an offline computation (ADR 0053 §2) and has no time budget. ADR 0088 §6.2 stands: gate M1 does not wait for WP-EOS2, for J2 or for analytic partials of the EOS. Nothing is ordered from WP-EOS on the ground of this estimate.
2. **Measured first**, with the trial table EOS at the initial state of the M1 model, and posted on PR #153 before the long run:
   - one residual (done: 2.4 s);
   - one assembly of the Jacobian, split into the pipes and the nodes, with the counters of ADR 0088 §2.4 for that assembly alone;
   - one factorization, and one preconditioned Krylov iteration;
   - from the stand-in run, the counts that multiply them: residuals (450), Jacobian assemblies and factorizations (not reported so far), Krylov iterations (155), and the same for certify with the additional rows of §2.6.
   The estimate of the run is the sum of counts times unit costs. It replaces "well over 100 min".
3. **If the Jacobian assembly dominates** through the EOS, the figures of item 2 come back here as a design brief (exact partials of the inverse maps, or reuse of the linearization under ADR 0068). No change of the solver defaults is made to shorten the run.
4. **The run.** It is restartable: the state is written after every accepted pseudo step, and a run may start from a stored state or from the stand-in solution. That is admissible because every test of the certificate is evaluated at the final state and none depends on the path (ADR 0024 §6); the counts of all parts are reported with the result. It runs once with the trial table after SS-CERT is merged, as development evidence of the rank and of test (a) with water properties, and once per gate attempt with the EOS of P6.
5. **Not in hosted CI.** The long run is not a CTest of the hosted workflow. Tests that need it read its results file and skip (77) without it, as the pump table tests do.

## Alternatives considered

- **Treat the failure as a defect and set the declared temperature to the node temperature.** Rejected: §1.3. It would also hide the flow instead of bounding it.
- **Exclude the replaced rows from (a).** Rejected. A source in a declared branch, or a branch that cannot be at rest, would then pass (a), (b) and (c), and (d) only sees the velocity.
- **Bound 1 + √n (1 + s)/σ_min for the replaced rows.** Rejected as the bound of record: §2.7.
- **Tighten the solve until the replaced rows pass at 1.** Rejected: the stopping rule of the solved system is its certificate bound (ADR 0024, ADR 0079), and a tolerance chosen to pass a test is excluded by ADR 0016.
- **Evaluate the unmodified rows at the state with the branch momentum set to zero.** Rejected: measured, context item 5.
- **Wait for WP-EOS2 before any table run.** Rejected: ADR 0088 §6.2, and the gate needs the EOS of P6 through the same path in any case.

## Consequences

- New issue SS-CERT in WP-SS. PR #153 stays a draft; its certificate stays `not_certified` until SS-CERT is merged and the figures of §3 are posted.
- `docs/steady.md` §10 states test (a) as in §2.
- PR #153 posts the cost split of §7.2 before a table run.
