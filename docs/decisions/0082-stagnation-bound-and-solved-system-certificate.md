# 0082. Stagnant branches: the solved system must hold at a certified state, and the stagnation bound of ADR 0070 §6

Status: Accepted

Source: issue #168 (open item 2 of PR #173), review 6386094314 of PR #173 (B1, N1), ADR 0070 §3 to §6, ADR 0024 §6, ADR 0026 §5, ADR 0017, ADR 0079, T8 Def. 5.1

Summary: **With declared stagnant branches a state is `certified` only if four tests pass at the same state: the certificate test of the unmodified residual, the certificate test of the solved (replaced) system, the rank check of the solved system, and the stagnation bound; no solve is run on the unmodified system.** The bound of ADR 0070 §6 is the first-order distance of the state from the exact root of the solved system: |q₁(ξ)| ≤ B·U_q1 in every element of a declared pipe, with B = √(N+1)·√n·γ_n·(1+s)/σ_min, s the largest scaled residual of the solved system at the state and σ_min the smallest singular value of its D17-scaled Jacobian there. B ≥ 1 or not finite means that the bound is not available and the state is `not_certified`. A plain γ_n·U bound is rejected: it bounds a residual, not an unknown. ADR 0082.

## Context

- ADR 0070 §6: "The driver reports the largest |u| in each declared branch at the certified state against its rounding bound; above the bound the state is `not_certified`." The bound is not defined there.
- PR #173 at `28f69be` uses √(N+1)·√n·γ_n·max(1, s)/σ_min in units of the momentum magnitude, with s the scaled residual of the solved system. Its description reports that a plain γ_n·U bound is exceeded about 1.3 times at a certified state.
- Review 6386094314, B1: `certify()` tests the unmodified certificate, the rank of the solved system and the stagnation bound, and nothing tests that the state is a root of the solved system. Reviewer's probe (not committed): ρ_UH times 1.05 at fixed E_UH gives 300 K against the declared 315 K and is reported `certified` in 1 solve, with a solved-system scaled residual of 2.005e12. The factor max(1, s) widens the bound as the state leaves the declared temperature. The same can happen when the certificate solves of the unmodified system take a step: that Jacobian is singular in the branch temperature (σ_min/σ_max 5.4e-21 as drawn).
- Run for this record: `test_network_steady` of PR #173 at `28f69be`, built with GCC 13.3 (RelWithDebInfo), all 8 cases pass. Test (b): n = 168, N = 2, γ_n = 1.599e-14, σ_min = 1.157e-4, factor 3.103e-9 (so s ≤ 1 there), UHP/UH max |u| 3.651e-13 m/s (3.307e-7 of the bound), SURGE max |u| 7.249e-12 m/s (6.729e-6 of the bound); ring velocity 30.26 m/s. A flowing pipe declared stagnant: 29.42 m/s, 1.363e7 times the bound. The reviewer's probe was not rerun here.
- ADR 0026 §5: the solved system is rank deficient iff a pivot fails or σ_min ≤ γ_n σ_max. A system that is just regular therefore allows γ_n/σ_min up to 1/σ_max.

## Decision

1. **Four tests at one state.** With at least one declared branch, `NetworkSteady::certify` returns `certified` at w only if all of these hold at w:
   - (a) the certificate test of ADR 0024 §6 on the unmodified residual (ADR 0070 §4);
   - (b) the same test on the solved system, that is, on the residual with the replaced rows;
   - (c) the rank check of ADR 0026 §5 on the solved system: evaluated and regular (ADR 0070 §5);
   - (d) the stagnation bound of item 3 in every declared branch (ADR 0070 §6).
   Otherwise the status is `not_certified` and the message names every test that failed.
2. **No solve on the unmodified system.** Tests (a) and (b) are the driver's `probe`: one default solve on a copy, certified iff it returns at the initial guess. `certify` does not change w when branches are declared. The repeated solves of T8 Prop. 5.2 belong to the solved system, which is the regular one; a solve of the unmodified system can move the state along its kernel and is not run. Without declared branches `certify` is the driver's `certify`, as before.
3. **The bound.** Let Ĵ = T⁻¹ J U be the D17-scaled Jacobian of the solved system at w, σ_min its smallest singular value from test (c), γ_n the rounding bound of the operation count of the solved system, and s = max_i |G_i|/(γ_n T_i) of the solved system at w. Then
   - B = √(N+1) · √n · γ_n · (1 + s) / σ_min;
   - a declared pipe passes if |q₁(ξ_j)| ≤ B · U_q1 at every CGL node of every element, with U_q1 the largest D17 momentum magnitude of the element;
   - a declared dead-end node passes if ρ̂|u*| ≤ B · ρ_J c_J at each of its ports, with ρ_J c_J from the node magnitudes of ADR 0064.
4. **Where it comes from.** The computed residual is at most s γ_n T_i and its evaluation error at most γ_n T_i, so the scaled residual of the exact arithmetic is at most (1 + s) γ_n in every row and at most √n (1 + s) γ_n in the 2-norm. To first order the scaled distance of w from the exact root of the solved system is that over σ_min. A pipe value is a sum of N+1 coefficients with |T_a| ≤ 1, which gives √(N+1). The exact discrete root of the solved system is taken to be at rest in a branch without throughflow; test (b) measures this for N = 2 with gravity (velocities at 1e-7 to 1e-5 of the bound). If a discretization leaves a velocity of the size of the truncation error in such a branch, test (d) fails, and that is the intended result.
5. **(1 + s), not max(1, s).** Both terms of item 4 are present at once. After item 1(b) and ADR 0079, s ≤ 1 at every certified state and B ≤ 2 √(N+1) √n γ_n / σ_min. Until ADR 0079 is implemented, rows below the largest of their group may have s_i > 1 at a state that passes (b); s is then what is measured, and it is reported.
6. **Bound not available.** If σ_min was not evaluated (ADR 0049), or B is not finite, or B ≥ 1, test (d) fails. B ≥ 1 means that the bound exceeds the magnitude it is measured in: the first-order statement says nothing and a branch with sonic flow would pass. This is not a chosen threshold (ADR 0016).
7. **Reported**, per branch, in `StagnationReport` and in the gate report: max |u| in m/s, the bound as a velocity B·U_q1/(Aρ) in m/s, their ratio, s, σ_min and γ_n. The gate report of M1 also gives the smallest of the largest |u| over the pipes that are not declared stagnant. If the bound of a branch is not below that velocity, the test cannot separate a stagnant pipe from a flowing one in that model: the report says so and the item returns to the decision authority. The refinement held for that case is the row-wise bound γ_n Σ_i |(Ĵ⁻¹)_ki| (1 + s_i) for unknown k, of which item 3 is an upper estimate.
8. **Tests in PR #173.** A state at the wrong branch temperature (the reviewer's probe or an equivalent) is `not_certified` by test (b) alone. The flowing pipe declared stagnant stays `not_certified` by test (d) alone.

## Alternatives considered

- **γ_n · U.** Rejected. γ_n T_i bounds the rounding of a residual row. An unknown is known to that over σ_min. The description of PR #173 reports it exceeded 1.3 times at a certified state.
- **max(1, s) with no test of the solved system** (PR #173 at `28f69be`). Rejected: review B1.
- **Repeated solves of the unmodified system as its certificate.** Rejected: item 2.
- **The row-wise bound as the bound of record.** Not now: it needs rows of the inverse; in test (b) the estimate puts the flowing pipe at 1.4e7 times the bound and the stagnant ones at no more than 6.7e-6 of it. Item 7 keeps it.
- **A fixed velocity threshold.** Excluded by ADR 0016.

## Consequences

- PR #173: items 1 to 3, 6, 7 (the report fields) and 8; `docs/steady.md` §10 states the bound as in item 3.
- PR #153 (P4): item 7 in the gate report.
- ADR 0070 §4 to §6 are read with this record.
