# 0089. Rank evidence at M1 size: bidiagonalization and bisection with a stated enclosure, and "not evaluated" never passes a gate

Status: Accepted

Source: PR #153 (WP-S1; figures reported by its author to the decision authority on 2026-12-17), ADR 0026 §5, ADR 0049, ADR 0053 §2, ADR 0070 §5, ADR 0082, ADR 0084 §3 and §4, ADR 0088 §6, `SteadyDriver::rank_check` and `jacobi_svd` in `src/steady/driver.cpp` at `5ab17b2`

Summary: **The singular values of the rank check come from a Householder bidiagonalization of the D17-scaled Jacobian followed by bisection with Sturm counts for σ_min and σ_max: a direct method with a fixed operation count, so that a sweep cap can no longer withhold the verdict. The result is an enclosure σ̃ ± δ with δ the stated backward-error bound of the method; `regular` requires σ̃_min − δ > γ_n (σ̃_max + δ), the bound B of ADR 0082 uses σ̃_min − δ, `deficient` stays the rule of ADR 0026 on the computed values, and anything between is "not evaluated".** "Not evaluated" fails tests (c) and (d): no gate passes on it, no gate evidence and no snapshot is taken, and it returns to the decision authority. One-sided Jacobi stays as the refinement inside the undecided band and as the test oracle. Offline only, std C++ only. Owner: a new item of WP-SS (SS-RANK, risk R2), parallel to J1 and before P6; PR #153 changes no library header and reruns its rank check afterwards. Targets, reported and never asserted by a test: at most 5 minutes per system for the M1 model (n = 2351) from the assembled Jacobian, and δ at most 1 % of σ̃_min. For sizes at which the dense method gives no verdict or misses its time target, a structured two-sided enclosure is required and comes back here as a design brief. No computation was run for this record. ADR 0089.

## Context

### Reported measurements

From the author of PR #153 (branch `claude/wp-s1`), on the real APR1400 M1 topology with a closed-form stiffened-gas stand-in EOS. The author labels the run topology evidence, not gate evidence. Quoted as reported; the decision authority did not rerun them.

- n = 2351 unknowns, γ_n = 1.34e-11.
- Stage 1 with KINSOL defaults is certified-converged: 74 pseudo steps, 0 rejected, 147 Newton iterations, 450 residuals, 85 s; one residual takes less than 0.05 s.
- Largest |u| in the declared branches: SURGE 1.2e-3 m/s, UHP 4e-10 m/s.
- `jacobi_svd` reached `jacobi_max_sweeps` = 100 after about 36 minutes, for the solved system and for the system as drawn. By ADR 0049 the rank is "not evaluated": σ_min, σ_max and B are NaN, tests (c) and (d) of ADR 0082 are undecided.
- Earlier evidence: the reduced closed M1 shape with heat terms (#184) is regular at σ_min/σ_max = 6.0e-5.
- With the table EOS (candidate (B)) one residual takes 59 to 71 s, with 14 850 inverse maps of `GenericThermo` per residual. J1 (#186, PR #187, ADR 0088) addresses that.

### What the code does (read at `5ab17b2`)

- `rank_check` takes the assembled Jacobian as a dense matrix, scales it to Ĵ = T⁻¹JU, factors a copy with `lu_factor_checked` for the pivot test, and calls `jacobi_svd` (one-sided Jacobi, rotation threshold machine epsilon, V accumulated) for all singular values and the right singular vector of σ_min.
- `regular` is σ̃_min > γ_n σ̃_max on the computed values. No error bound of the decomposition enters the test or B.
- About 36 minutes for 100 sweeps is about 22 s per sweep. Why the sweeps do not end at this size is not known.

### What earlier records say

- ADR 0049: a decomposition that hit its cap gives no verdict; "a gate that requires the rank check cannot be evaluated on that report"; the non-dense σ_min estimate planned for the plant size follows the same rule.
- ADR 0082 §1(c) and §6: (c) needs "evaluated and regular"; (d) fails if σ_min was not evaluated.
- ADR 0084 §3: no M1 gate evidence and no snapshot before the rank check of the M1 model is regular.
- ADR 0053 §2: rank checks run offline only.

### Sizes

A dense matrix of n = 2351 has 5.5e6 entries (44 MB). Bidiagonalization without accumulated transformations costs about (8/3)n³ = 3.5e10 floating-point operations, less than one Jacobi sweep with V. The resolutions listed in PR #153 for N = 4 (11 455 and 22 255 unknowns) need 1 GB and 4 GB and about 115 and 850 times the operations.

## Decision

### 1. "Not evaluated" and the gates

1. "Not evaluated" is a third outcome of the rank check, next to `regular` and `deficient`. Tests (c) and (d) of ADR 0082 fail on it, as the code already does.
2. No gate passes with (c) or (d) not evaluated. No gate evidence and no IC snapshot is taken from such a state (ADR 0084 §3, ADR 0053 §4.1). There is no waiver and no substitute by the evidence of a smaller shape: the regular result of #184 remains what it is, evidence of the reduced shape.
3. The certified-converged stage 1 of PR #153 stays reported as topology evidence with (c) and (d) open.
4. A "not evaluated" result at a gate model returns to the decision authority with the figures of §5. Nothing is tuned to obtain a verdict (ADR 0084 §4).

### 2. The method of record: bidiagonalization and bisection

1. Ĵ is reduced to an upper bidiagonal matrix by Householder reflections from both sides (Golub–Kahan). The transformations are not accumulated.
2. σ_min and σ_max of the bidiagonal are found by bisection with Sturm counts on its Golub–Kahan tridiagonal (zero diagonal, off-diagonals d₁, e₁, d₂, e₂, …, eigenvalues ±σ_i). The start interval is [0, an upper bound of the norm of the bidiagonal]. Bisection ends when the two ends are neighbouring floating-point numbers. The number of halvings is bounded by the number format. There is no tolerance and no cap that can be reached, so this method cannot end without values.
3. The right singular vector of σ_min, which the report and ADR 0084 §4 need, is obtained from the LU factors that the pivot test already has, by inverse iteration on ĴᵀĴ (two triangular solve pairs per step), with a counted limit listed as a path parameter. With v the result, ρ = ‖Ĵv‖₂/‖v‖₂ is reported. ρ is an upper bound of σ_min up to the rounding of one product. The vector is a diagnostic: no test uses it. If the pivot test fails there are no factors, the verdict is `deficient` by the pivot test, and the vector comes from `jacobi_svd` if it converges and is otherwise reported as not available.
4. Everything is in-repo, std C++ only, in `stdg::steady` next to `jacobi_svd`. It runs offline only (ADR 0053). It is linear algebra on a matrix and adds no representation of a field, so D15 is not touched.

### 3. The enclosure

1. The method returns σ̃_min, σ̃_max and one number δ with |σ̃ − σ| ≤ δ for both. δ is the sum of
   - the backward-error bound of the bidiagonalization, of the form γ_k ‖Ĵ‖_F, with k from the counted operations of the reduction, and
   - the bound of the Sturm count and of the last bisection interval.
2. δ is derived, not chosen (D16). The derivation, with its sources, is written in `docs/steady.md` and next to the code, and δ is computed by the routine from n and ‖Ĵ‖_F. This record does not fix the constants. From memory and not derived here: the textbook bound for Householder reductions has k of the order n², which with ‖Ĵ‖_F ≤ √n (unit absolute row sums, T8 Prop. 4.1(a)) gives δ of the order 1e-8 to 1e-7 at n = 2351. That is far below 6e-5 and above γ_n σ_max. The implementer confirms or corrects this.
3. **A-posteriori guard.** ρ of §2.3 must satisfy ρ ≥ σ̃_min − δ less the rounding bound of the product. If it does not, the enclosure is contradicted: the outcome is "not evaluated" and it is reported as a defect of the routine.

### 4. The verdict

With the pivot test as today:

| Outcome | Condition |
|---|---|
| `deficient` | a pivot is zero or not finite, or σ̃_min ≤ γ_n σ̃_max (ADR 0026 §5, on the computed values, unchanged) |
| `regular` | no pivot failure and σ̃_min − δ > γ_n (σ̃_max + δ) |
| "not evaluated" | neither: the enclosure does not decide |

1. `regular` is the outcome that lets a gate proceed, so it carries the margin. `deficient` keeps its rule, so every shape that is deficient today stays deficient or moves into the band, never to `regular`.
2. **Refinement in the band.** If the outcome is "not evaluated" and the caller has not switched it off, `jacobi_svd` is run on Ĵ with its cap. If it converges, its values are used with the same table and with δ of the Jacobi method, which is derived and documented in the same way. If it reaches its cap, the outcome stays "not evaluated" (ADR 0049). The refinement can be switched off by the caller. That switch is a resource choice: it can turn a verdict into "not evaluated" and nothing else.
3. **The bound of ADR 0082.** B = √(N+1)·√n·γ_n·(1+s)/(σ̃_min − δ). ADR 0082 §3 is read with the lower end of the enclosure. B is not available if the outcome is not `regular`.
4. `Sensitivity` (stage 2, ADR 0049 §3) uses the same routine and table. On "not evaluated" stage 2 proceeds as ADR 0049 says.
5. ADR 0049 §2 is amended in one point: the Jacobi sweep cap can now be reached only inside the band or in the vector fallback of §2.3.

### 5. Reported

`RankReport` and the gate report give: the method that produced the values, σ̃_min, σ̃_max, δ, the ratio, γ_n, the outcome, ρ, the number of inverse-iteration steps, whether the refinement ran and how it ended, and the wall time of the reduction and of the whole check with host and build.

### 6. Larger models

1. The dense method is the method of record wherever it returns a verdict within its time target. It is not expected to do so at the N = 4 resolutions listed in PR #153: δ grows faster than n² and the operations as n³.
2. For those sizes the rank evidence is a two-sided enclosure of σ_min and σ_max from the structured factorization of the solver, under the same table of §4:
   - the upper end of σ_min and the lower end of σ_max from Rayleigh quotients of iterated vectors (inverse iteration or Lanczos); each is a bound for any vector, up to the rounding of one product;
   - the lower end of σ_min from a statement that holds for the whole spectrum, with a stated rounding bound. Candidates: an inertia count of the shifted augmented matrix, or a residual certificate with an approximate inverse.
   An estimate from an iteration alone is not accepted as the lower end of σ_min: convergence to the smallest singular value is not a bound. It may be reported.
3. Which candidate is taken is not decided here. The owner of the first model that needs it writes a design brief (D41) with the cost and the rounding bound, and the brief returns to the decision authority. It is needed before the first rank check that the dense method cannot decide, and for gate M2 (WP-S2, issue #95) at the latest. Until then such a model is "not evaluated" and §1 applies.

### 7. Owner and order

| Item | Content | Owner | Risk | Depends on | Needed for |
|---|---|---|---|---|---|
| SS-RANK | §2 to §5 in `stdg::steady`, tests of §8, `docs/steady.md` §6 | WP-SS, new issue and pull request on the integration branch | R2 | none | (c) and (d) at M1, gate M1 |
| P4 | rerun of the rank check and of `certify` on the M1 model, §5 in the gate report | WP-S1, PR #153 | R1 | SS-RANK | gate M1 |

```
SS-RANK ─┬─ #153: rank and (c)/(d) with the stand-in EOS (topology evidence)
J1 ──────┴─ P6 (#125) ── #153: rank and (c)/(d) with the EOS of the gate ── gate M1
```

1. SS-RANK is a new item, not part of PR #153: a library edit goes to the pull request of the owner (precedent ADR 0083, ADR 0088 §4.1). PR #153 changes no header of `stdg::steady`.
2. SS-RANK depends on nothing. It starts now, in parallel with J1, and does not wait for P6.
3. After SS-RANK is merged, PR #153 reruns the check with the stand-in EOS. That needs neither J1 nor P6, because the residual costs less than 0.05 s. A regular result is topology evidence. A deficient result returns here with its vector now, before P6 (ADR 0084 §4).
4. The rank evidence of gate M1 is taken with the EOS of the gate (ADR 0084 §3), so it comes after P6, and after J1 because the assembly of the Jacobian with a table EOS needs it.
5. Gate M1 therefore needs J1, P6 and SS-RANK. The lead opens the issue for SS-RANK and adds it to the "Depends on" lines of PR #153.

### 8. Tests of SS-RANK

1. On the shapes of the existing steady tests, the new routine and `jacobi_svd` agree within the sum of their δ, and every existing verdict (`regular`, `deficient`) is unchanged.
2. Matrices with known singular values (a diagonal matrix times products of reflections), with σ_min far above, inside and below the band: each of the three outcomes occurs where the table says.
3. A matrix on which the refinement is switched off in the band gives "not evaluated", and `certify` rejects with (c) and (d).
4. The guard of §3.3 holds on every case.
5. No test asserts a time, a sweep count or a number of inverse-iteration steps.

### 9. Acceptance figures

Wall times and bound quality are reported with host, build and counts and are judged by the decision authority. No test and no CI job fails on them (D16, ADR 0052 §8). The merge evidence is the hosted `CI ok` (D42).

| Quantity, M1 model of PR #153 (n = 2351), host and build of the 85 s solve | Target |
|---|---|
| Rank check of one system, from the assembled Jacobian to the verdict, vector included | at most 5 minutes |
| Solved system and system as drawn together, refinement off for the system as drawn | at most 10 minutes |
| δ/σ̃_min of the solved system | at most 1e-2, so that B moves by at most 1 % |
| Outcome of the solved system | `regular` or `deficient`, not "not evaluated" |
| ρ/σ̃_min | reported |

The 5 minutes are about ten times the estimate from the operation count and the measured 22 s per Jacobi sweep. If a target is missed, PR #153 posts the figures of §5 and the question returns here before anything else is changed. The binding rules are §1 and §4, not these figures.

## Alternatives considered

- **Raise or remove the sweep cap.** Rejected: 100 sweeps took 36 minutes without an end, and an iteration without a bound can hang a gate run (ADR 0049).
- **One-sided Jacobi with a QR preconditioner as the method of record.** Not adopted: it usually needs few sweeps and keeps high relative accuracy, but it is still an iteration with a cap, and the cause of the present failure is not known. Jacobi stays as the refinement, where its relative accuracy is what is wanted.
- **Implicit-shift QR iteration on the bidiagonal.** Not adopted: an iteration with a cap again. Bisection for the two values that are needed has a bounded count and needs no convergence test.
- **σ_min by inverse iteration or Lanczos on the LU factors alone.** Rejected as the evidence: it yields an upper bound of σ_min, and B and `regular` need a lower bound. It is used for the vector and for the guard.
- **Lower bound from the explicit inverse, 1/√(‖Ĵ⁻¹‖₁‖Ĵ⁻¹‖_∞), at M1 size.** Not adopted as the value of record: it is rigorous but can be loose by a factor up to √n, and B is compared with measured velocities. It is a candidate of §6.
- **Singular values from ĴᵀĴ.** Rejected: γ_n² is below the unit round-off, so the deficient level cannot be resolved.
- **Let the gate pass with (c) and (d) not evaluated, on the evidence of the reduced shape.** Rejected: ADR 0084 §3, and the reduced shape is not the model.
- **A third-party SVD.** Excluded by the project rules.
- **The change inside PR #153.** Rejected: §7.1.

## Consequences

- WP-SS: new issue and pull request SS-RANK (§2 to §5, §8); `docs/steady.md` §6 states the method, δ with its derivation, the table of §4 and the path parameters.
- PR #153: no library change; reruns after SS-RANK with the stand-in EOS and again with the EOS of the gate; §5 and §9 in the gate report; SS-RANK in its "Depends on" lines.
- ADR 0026 §5, ADR 0049 and ADR 0082 §3 and §6 are read with §3 and §4 of this record.
- WP-S2 (#95): the design brief of §6.3.
- Open: the constants of δ (§3.2), with the implementer; the structured method (§6), with the brief.
