# 0049. Rank check of the steady Jacobian: the scaling it uses, and a singular value decomposition that did not converge

Status: Accepted

Source: issue #146 items N2 and N4, PR #145

Summary: **"D17-scaled" in D26 §5 means T⁻¹JU with T = |J|U; a decomposition that hit its sweep cap gives no verdict.** The rows are scaled by the row magnitudes T and the columns by U, not by `f_scale`, whose B belongs to a residual and not to the matrix. The sweep cap of the Jacobi decomposition is a listed resource limit (D24 §2). If the cap is reached the singular values are reported as not available: the rank check is neither deficient nor regular, the gate that needs it is not evaluated, and `calibrate` does not return `unsolvable` on that ground; the pivot test still applies. ADR 0049.

## Context

- D26 §5: the rank check is "the singular values of the D17-scaled bordered steady Jacobian"; the model is rank deficient if a pivot is zero or not finite or if σ_min ≤ γ_n σ_max, "the round-off level of the scaled matrix". The same rule is applied to the scaled Σ before stage 2 (T8 Algorithm 8.7, PR #145).
- PR #145 scales the rows by 1/T. Review item N4: this equals the D17 `f_scale` up to a constant only where B is below the D17 floor in every field, which holds at a certified state and not at an arbitrary stage 1 state.
- T8 Prop. 4.1(a) (PR #123): T⁻¹JU has unit row sums of absolute values, for any J with T_i > 0.
- Review item N2: `jacobi_svd` stops after 100 sweeps without saying so, and both the rank verdict and `unsolvable` use its output.

## Decision

1. **Scaling.** The matrix of the rank check is T̂⁻¹JÛ with T = |J|U and the D17 magnitudes U. Each row is then of unit size in its own terms, which is what makes γ_n σ_max the round-off level. `f_scale` = 1/max(B, 100γ_nT/u^(1/3)) is not used: B is a property of the residual at a state, and with it the verdict would depend on how far the state is from the root. The implementation is right; `docs/steady.md` states the reason.
2. **Sweep cap.** The cap on Jacobi sweeps is a resource limit. It is listed with its value among the path parameters (D24 §2), and no test asserts it. The rotation threshold (machine epsilon) is not a chosen number. (Amended by ADR 0090: the threshold is eps·√m, m the number of rows, the rounding level of the inner product it tests; eps alone is below that level and the sweeps need not end. Still not a chosen number. Decision 3 is unchanged.)
3. **Non-convergence gives no verdict.** If a sweep still rotates a pair when the cap is reached, the decomposition reports it and its singular values are not available. Then:
   - `rank_check` reports "not evaluated", not "regular" and not "deficient". A gate that requires the rank check (D26 §5) cannot be evaluated on that report.
   - `calibrate` does not return `unsolvable` from singular values that are not available. A zero or non-finite pivot still gives `unsolvable`. Otherwise stage 2 proceeds, and the report states that the rank verdict of Σ was not available; acceptance is the certificate in any case.

## Alternatives considered

- **Rows scaled by `f_scale`.** Rejected, see Decision 1.
- **Treat non-convergence as deficient.** Rejected: it would report a model defect that was not shown.
- **Remove the cap.** Not adopted: an iteration without a bound can hang a gate run; with Decision 3 the cap cannot change a verdict.

## Consequences

- WP-SS (issue #146 N2, N4): a convergence flag on `jacobi_svd`, the "not evaluated" outcome, the documentation of the scaling and of the cap.
- The non-dense σ_min estimate planned for the plant size (WP-S2) follows the same rule: no verdict from an estimate that did not converge.
