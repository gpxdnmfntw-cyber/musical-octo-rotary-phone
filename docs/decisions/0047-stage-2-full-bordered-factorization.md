# 0047. Stage 2 of the calibration: the full bordered factorization meets D26 §4

Status: Accepted

Source: issue #88 (decision request on the stage-2 linear solve), PR #145, review 6384009116 item B3

Summary: **For a network that `NetworkSolver` factorizes directly, stage 2 factorizes the whole bordered Jacobian, with λ and θ in the border; a frozen Σ̃ is not required.** This is T8 Prop. 8.11 with P_J = J and satisfies D26 §4, once the report D26 §4 asks for exists: the smallest pivot of each pipe factorization and of the Schur complement relative to its block norm, and the Krylov iterations per Newton iteration. Σ at the stage 1 state is still computed and reported, and still decides `unsolvable`. The block-triangular form with Σ̃ (Prop. 8.12) remains the form for a system that is not factorized directly. ADR 0047.

## Context

- D26 §4: the field solves of stage 2 use the exact line solve of T7 Prop. 3.2 with the borders of Prop. 3.3 on the unshifted steady Jacobian, with "junction, volume-node and global unknowns, the level border of a closed loop and one element of every ring in the border", and "Σ̃ of Prop. 8.12 is computed from p such solves at the stage 1 state and kept fixed in stage 2".
- T8 Prop. 8.11 (proved): with P_J = J the preconditioned matrix is the identity. Prop. 8.12 (proved): with the exact field solve and a frozen Σ̃, GMRES needs at most p + 2 iterations.
- PR #145 assembles [J G_θ; c_w c_θ] with the level border as one `precond::NetworkMatrix`, the pipe as a `BlockLine`, λ and θ as globals, and factorizes it with `NetworkSolver`. Reported: the calibration test recovers K to 4.5e-12 with one stage-2 solve.
- Review item B3: the pivot figures and the Krylov-per-Newton ratio of D26 §4 are not in the reports, although `NetworkSolver` exposes `lines`, `schur_pivot_ratio` and `schur_failed`.

## Decision

1. **Accepted.** θ is a set of global unknowns, and D26 §4 already places global unknowns in the border. With θ there, the Schur complement contains Σ at the current iterate, so every factorization is exact for the bordered system. This is stronger than Prop. 8.12 with a frozen Σ̃ and costs the same p line solves, per factorization instead of once; p is 7 or 8 for the plant (T8 §8.4).
2. **The sentence of D26 §4 on Σ̃ is read as a permission.** It is not required where the whole bordered system is factorized. It remains the form of record for a system whose field block is not factorized directly; that case needs no new ruling.
3. **Σ at the stage 1 state** is still computed from p solves with the stage 1 factorization and reported with its scaled form, condition number and sign check (T8 R7). The rule for `unsolvable` is applied to it before stage 2 (D26 §5 criterion, ADR 0049).
4. **The report of D26 §4 is part of meeting it** (review item B3): for the last factorization of stage 2, and of the last pseudo-steps without shift, the smallest pivot of each pipe factorization and of the Schur complement relative to its block norm; and the Krylov iterations per Newton iteration of stage 2. The values are reported and not judged (D16), except a zero or non-finite pivot.
5. **"Exact" holds while the factors are current.** KINSOL reuses the preconditioner between setups, so GMRES can need more than one iteration; the reported ratio shows it. No setup frequency is prescribed here; it is a path parameter (D24 §2).
6. **A factorization that fails in stage 2** (zero or non-finite pivot) is a failed solve: the target path of Algorithm 8.7 is halved, and the status is `stalled` below u^(2/3). At the stage 1 state the two causes are told apart beforehand: the rank check of the stage 1 system, then Σ.

## Alternatives considered

- **Require the frozen Σ̃ of Prop. 8.12 as D26 §4 is worded.** Rejected: it is the weaker preconditioner at the same cost, and its purpose was to give the field solve a global component, which the full factorization has.
- **Rule on the request without the report.** Rejected: D26 §4 names the report, and it is the only evidence of the health of the factorization at plant size.

## Consequences

- PR #145: fix B3 as the review states. The request is then met without further ruling.
- T8 R10 and Remark 8.13 (PR #123) may state that Σ̃ is needed only without a direct factorization; an addendum, not a condition for its merge.
