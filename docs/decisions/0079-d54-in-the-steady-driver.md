# 0079. Solver scaling: ADR 0054 applies to the steady driver and to the steady certificate

Status: Accepted

Source: PR #171 (open item 1), ADR 0054 §1 to §3 and §5, ADR 0024 §6, ADR 0045, ADR 0053, ADR 0064, ADR 0070

Summary: **The steady driver scales with S_i = T_i · max(B_f/T_f, 100 γ_n/u^(1/3)), with one field per unknown field of the law over the whole steady solve; ADR 0017's absolute B per element and component is retired there too.** The cause of the stall in ADR 0054 is the grouping, not the time direction: rows without residual sit at the round-off floor next to rows that carry it, and the line search rejects the Newton step. A steady solve from rest or with a local source has that pattern, runs KINSOL with the same line search, and feeds the certificate of the M1 snapshots. With the field factor the certificate test holds exactly when |F_i| ≤ γ_n T_i for every row, which ADR 0054 §3 already states; with ADR 0017 a row with small terms passes up to 0.01 u^(1/3) B. Being offline (ADR 0053) removes the time limit, not the stall. The change is its own pull request after PR #171; no M1 gate evidence is taken before it. Not measured for this record. ADR 0079.

## Context

- PR #171 implements ADR 0054 for the slabs and leaves `src/steady/driver.cpp` and `SlabSteady::residual_fields` on ADR 0017: `residual_group_max` over one group per element and component, then `d17_scales`. It asks whether ADR 0054 applies.
- The driver computes the scaling at the current iterate (the state is its own predictor, ADR 0024 §6) at every pseudo-step, for the shifted problem with row sizes T (1 + 1/Δτ) (ADR 0045), and tests the certificate as ‖f_scale H‖∞ ≤ 0.01 `fnormtol`.
- ADR 0054 §2 item 1: a row with no predictor residual gets a residual of second order in the Newton step; if its weight exceeds that of the rows with residual by more than the ratio of their term sizes, it decides the line search. Measured there for slabs: weights 7.3e5 to 7.3e6 against 1.75, 200 Newton iterations without convergence.
- ADR 0054 §3 states the certificate and T8 Prop. 5.2 for the new scale, and §5 names the certificate among the users of the current T. ADR 0024 §6 states the certificate for ADR 0017: |F_i| ≤ max(γ_n T_i, 0.01 u^(1/3) B), and B ≤ γ_n T_i at the largest entry of each group.
- On the branch of PR #173, `NetworkSteady::residual_fields` also returns one field per pipe element and component, one per node row, and the replaced energy rows of a stagnant branch (ADR 0070) as fields of their own.
- No steady solve has been reported to stall for this reason. No computation was run for this record: the decision is argued from the measured mechanism of ADR 0054.

## Decision

1. **ADR 0054 applies to every steady solve of `stdg::steady`.** For the field rows: B'_i = T_i B_f / T_f (`field_predictor_scale`), then `d17_scales`. B_f and T_f are maxima over every row of the field in the whole solve, at the state the scaling is computed at.
2. **Fields.** One field per unknown field of the fluid law over all elements of all pipes. Node mass and energy rows join the mass and energy fields of the law, and the critical-flow row the momentum field (ADR 0064). Rows of another unknown type are fields of their own: the replaced temperature rows of stagnant branches (ADR 0070) are one field; each border row and each calibration row stays a field of its own, as implemented, because these rows are different equations with different units. For a field of one row the scale is max(B_i, 100 γ_n T_i / u^(1/3)), which is ADR 0017.
3. **Shifted problem.** The row sizes of the shifted problem are T (1 + 1/Δτ) in every row, so B_f / T_f · T_i does not depend on Δτ. The driver passes B' with the shifted T to `d17_scales`, as it passes B today. The pseudo-mass diag(T/U) is unchanged.
4. **Certificate.** Unchanged in its definition (ADR 0024 §6: `KIN_INITIAL_GUESS_OK` of the steady residual scaled at the state). With this scale it holds exactly when |F_i| ≤ γ_n T_i for every row (ADR 0054 §3), so it is not weaker than before in any row. The bound on the repeats is that of ADR 0054 §3. The reported `max_scaled_residual` = max |F_i| / (γ_n T_i) is unchanged.
5. **Offline is not an exemption.** ADR 0053 moves the steady solve out of the frame; ADR 0054 §5 and ADR 0077 keep held quantities out of it. Neither says that an offline solve may keep a scaling that stalls. `residual_group_max` is removed when the last caller is gone.
6. **Where.** One pull request of risk R2 by the owner of PR #171, opened when #171 is merged; #171 is not held for it and notes it in `docs/solver.md`. It changes `src/steady/driver.cpp`, `SlabSteady::residual_fields`, and `NetworkSteady::residual_fields` if PR #173 is merged by then; otherwise #173 adapts when it merges the integration branch.
7. **What that pull request reports**, before and after: for `test_steady_pipe` and `test_steady_loop` the status, pseudo-steps, rejected steps, residual evaluations, Krylov iterations, certificate repeats and `max_scaled_residual`; the closed loop from rest of ADR 0045 (N = 3, K = 10 and 20) the same way, with the rule of ADR 0045 applied to the new table.
8. **Return rule.** If a state that is `certified` today is not certified with the new scale, if a solve that converges today does not, or if the rule of ADR 0045 would change the default continuation, the table returns to the decision authority before the merge.
9. **M1.** No M1 gate evidence and no IC snapshot (ADR 0053) is produced with the ADR 0017 grouping once that pull request is merged, and the M1 gate report is not taken before it.

## Alternatives considered

- **Leave the steady driver on ADR 0017 because it is offline.** Rejected: the stall is not a cost; a solve that ends at the iteration limit yields no certificate. Two definitions of the certificate would also stand side by side (ADR 0054 §3 and the code).
- **Decide after a steady stall is measured.** Rejected: the first place it would show is the M1 solve from rest, which is the gate.
- **Do it inside PR #171.** Rejected: #171 is ahead of PR #148 (ADR 0054) and its evidence is complete for the slabs; the steady evidence is a separate table.
- **Absolute B per field over the solve** (alternative (A) of ADR 0054). Rejected there, for the same reason here: an absolute B is not comparable between pipes of different area and element size.

## Consequences

- ADR 0017 no longer describes any solve by itself; it is read with ADR 0054 everywhere.
- ADR 0024 §6 is read with ADR 0054 §3 for the row-wise form of the certificate.
- T8 Def. 5.1 and Prop. 5.2 are amended at the next revision of T8 (issue #141), as ADR 0054 §3 says.
