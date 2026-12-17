# 0090. Rank check (amends D49 §2): the pair threshold of the one-sided Jacobi decomposition is eps·sqrt(rows)

Status: Accepted

Source: PR #187 (J1, item 2 of its description), review 6391645484 item N7, ADR 0049 §2 and §3, ADR 0088 §2.1, ADR 0089 (PR #188)

Summary: **A pair of columns counts as orthogonal when |aᵢ·aⱼ| ≤ eps·√m·‖aᵢ‖‖aⱼ‖, m the number of rows; the hunk of PR #187 stays.** ADR 0049 §2 called machine epsilon "not a chosen number", but eps is below the rounding error of the computed inner product (up to m·eps/2), so the sweeps need not end; PR #187 shows it on the bordered ring (n = 78, rotating at 1.1 eps until the cap). eps·√m is a formula in the size of the matrix, not a tuned value, and it is the default of LAPACK `DGESVJ` when singular vectors are computed. Each singular value keeps a relative error of at most about (n−1)·eps·√m/2, 7.6e-14 at n = 78, independent of the condition number, so a verdict σ_min > γ_n σ_max can change only where the ratio is within that relative distance of γ_n. ADR 0049 §3 is unchanged: a cap that is reached still gives "not evaluated", and the threshold is not raised to obtain a verdict. ADR 0090.

## Context

- ADR 0049 §2: "The rotation threshold (machine epsilon) is not a chosen number." `jacobi_svd` rotates a pair while |γ| > eps·√(αβ), with α, β, γ the computed aᵢ·aᵢ, aⱼ·aⱼ, aᵢ·aⱼ, and reports convergence when a sweep rotates nothing.
- PR #187 stops the junction star solves at their acceptance level (ADR 0088 §2.1). The Jacobian of the bordered ring of `test_network_steady` (n = 78) then carries that round-off. As reported there, the sweeps kept rotating one pair at 1.1 eps (2.45e-16) until `jacobi_max_sweeps` = 100, and the rank check ended "not evaluated" with gcc and clang. With eps·√rows it is decided. The review reproduced the failure by reverting the hunk.
- The computed γ of two columns of m entries has an error of at most γ_m‖aᵢ‖‖aⱼ‖, γ_m ≈ m·eps/2 (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Ch. 3, the bound the project uses for D17), and of about eps·√m when the rounding errors of the terms do not add up. A test at eps asks for more than the computed number resolves for every m > 2: a pair at the noise level can be rotated in each sweep without its computed value falling. That it ended before PR #187 was a property of those matrices.
- LAPACK `DGESVJ` (Drmač; source and its header read for this record, Reference-LAPACK `SRC/dgesvj.f`): the stopping criterion is max |aᵢ·aⱼ|/(‖aᵢ‖‖aⱼ‖) < CTOL·EPS, with the default CTOL = √M when singular vectors are computed and CTOL = M when they are not; a user value below one is refused. Its header cites, for the accuracy, Demmel and Veselić, "Jacobi's method is more accurate than QR" (SIAM J. Matrix Anal. Appl., 1992), and for the algorithm Drmač and Veselić, "New fast and accurate Jacobi SVD algorithm I, II" (SIAM J. Matrix Anal. Appl., 2008; LAPACK Working Notes 169, 170). Those papers were not reread for this record; what is taken from primary text is the `DGESVJ` source.
- `jacobi_svd` accumulates V, and `rank_check` reports the singular vector of σ_min. That is the √M case.
- ADR 0089 (PR #188, open) makes a Householder bidiagonalization with a bisection enclosure the method of record for rank evidence and keeps the Jacobi decomposition as the refinement inside the undecided band and as the test oracle (SS-RANK, #189, in progress).

Accuracy with a threshold τ (derived for this record, not measured). At convergence the columns are C = BD, D the column norms, B with unit columns and BᵀB = I + E, |E_ij| ≤ τ, so ‖E‖₂ ≤ (n−1)τ. Then σ_k(C)/d_k lies between σ_min(B) and σ_max(B), d_k the sorted column norms, that is, within √(1 ± (n−1)τ). The reported value d_k has a relative error of at most about (n−1)τ/2 for every k, the smallest included, whatever the condition number. For n = m = 78: 8.5e-15 with τ = eps, 7.6e-14 with τ = eps·√m. The error of the rotations themselves (Demmel and Veselić: relative, governed by the condition number of the column-scaled matrix) does not depend on τ.

## Decision

1. **Threshold.** A pair is rotated while |γ| > eps·√m·√(αβ), m the number of rows of the matrix passed to `jacobi_svd`. ADR 0049 §2 is amended in its last sentence: the threshold is eps·√m, the rounding level of the inner product it tests. It is a formula, with no constant to choose; it is not an option of any interface, it is not a path parameter, and no test asserts its value.
2. **PR #187 keeps the hunk.** Required there with it: the comment in `driver.cpp` and the documentation of `jacobi_svd` in `driver.hpp` cite this record, and `docs/steady.md` states the threshold in one sentence where it describes the sweep cap. Nothing else is asked of PR #187 on this point; item N7 is closed.
3. **"Not evaluated" is unchanged** (ADR 0049 §3). If a sweep still rotates a pair at the cap, the singular values are not available, `rank_check` reports "not evaluated", and `calibrate` does not return `unsolvable` on that ground. The threshold is not raised further, to m·eps or to any measured level, in order to turn "not evaluated" into a verdict: a matrix on which eps·√m does not end goes to the method of ADR 0089, or is reported as it is.
4. **Verdicts.** The rule σ_min > γ_n σ_max is applied to the computed values as before, and no band is added to it here. With item 1 the ratio σ_min/σ_max carries a relative error of at most about (n−1)·eps·√m from the stopping test, far inside the distance of the ratios measured so far from γ_n (ADR 0084: 1e-4 for regular, 1e-16 to 1e-21 for deficient, γ_n = 1.6e-14). The treatment of a ratio near γ_n is that of ADR 0089 (the enclosure and its "not evaluated" band) once SS-RANK is merged.
5. **With ADR 0089.** The same threshold holds where the Jacobi decomposition is the refinement or the oracle. The "δ of the Jacobi method" that ADR 0089 asks SS-RANK to derive contains the term (n−1)·eps·√m/2·σ̃ of the stopping test, next to the rotation error. SS-RANK also reports whether the M1 system (n = 2351), which reached the cap with the threshold eps (ADR 0089, Context), ends with this one; that the cap there had the same cause is possible and not shown.

## Alternatives considered

- **Keep eps and drop the hunk until SS-RANK.** Rejected: `test_network_steady` would end "not evaluated" on the integration branch between the merge of J1 and that of SS-RANK, and gate M1 waits for J1 (ADR 0088). ADR 0089 keeps the Jacobi decomposition, so the stall would stay in the refinement and in the oracle.
- **m·eps, the worst-case bound of the inner product (the `DGESVJ` default without vectors).** Not adopted: the singular vector of σ_min is reported, the relative error bound of the values would be about n·m·eps/2 (6.8e-13 at n = 78), and the observed stall, 1.1 eps, is a factor 8 below eps·√78. If eps·√m stalls on a later matrix, item 3 applies.
- **A measured threshold (a multiple of the observed 1.1 eps), or a threshold as a path parameter.** Rejected: that would be a chosen number, which ADR 0049 §2 rightly excludes.
- **Raise the sweep cap.** Rejected: a pair at the noise level does not converge with more sweeps.
- **Stop when the largest computed cosine no longer decreases.** Not adopted: it needs a history and a rule for "no longer", and gives no bound of the kind in Context.

## Consequences

- PR #187: item 2. A one-line note is added to ADR 0049 §2 by this record's pull request.
- The bound (n−1)·eps·√m/2 is derived, not measured; the figure 1.1 eps and the two outcomes of the ring are as reported by PR #187 and its review. No computation was run for this record.
- SS-RANK (#189): item 5.
