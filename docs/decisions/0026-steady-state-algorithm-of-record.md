# 0026. Steady state: staged calibration, null-transient slab size, linear algebra of the unshifted solve, and the status of the continuation algorithm

Status: Accepted

Source: PLAN.md D26, PR #123

## Context

Theory chapter T8 (PR #123, `docs/theory/T8-steady-state.md`, issue #86) answers the three tasks that ADR 0024 gave it and asks for six decisions (chapter §10):

- Q1: Algorithm 4.8 (continuation with a step rule from the linearization defect) against the pseudo-transient continuation (PTC) of the current wrapper;
- Q2: the slab size of the null transient, which D21 leaves open;
- Q3: staged calibration (Algorithm 8.7) as the algorithm of record;
- Q4: the preconditioner of the unshifted steady Jacobian in stage 2;
- Q5: the count of inputs for the two-phase pressurizer node at M2, and its rank check;
- Q6: Kelley and Keyes (1998), which nobody in the project has read.

Evidence used:

- T8 at the head of PR #123, with its 55 checks (`docs/theory/checks/t8_*.py`). Their scope, as the chapter states it: a single-phase perfect-gas loop with at most 32 elements, exact linear solves and a Python emulation of KINSOL's stopping tests. Not the n-phase model and not KINSOL.
- Algorithm 4.8 on that loop from rest: 20 pseudo-steps, 51 Newton iterations, no rejection; 19 to 22 pseudo-steps for four resolutions (P1, P14). No run of the current wrapper form on the same problem is reported.
- Calibration: rows without pseudo-mass give a Schur complement of order $\Delta\tau^d$, $d\ge1$ (Prop. 8.4, proved to first order; scaled condition number $2\times10^{17}$ at $\Delta\tau=10^{-3}$). A reversed row gives a real unstable pseudo-mode (Prop. 8.5, proved). With correctly oriented rows the bordered toy system still has 12 complex eigenvalues with negative real part (Remark 8.6, numerical). Staged: one bordered solve, 42 Newton iterations (C5). Simultaneous: 23 pseudo-steps and 65 Newton iterations to the same root (C7).
- Null transient: the amplification of a real growth rate $\sigma$ per slab exceeds one only for $\sigma\Delta t<z^*_{N_t}$, with $z^*=2,\,6,\,11.84,\,19.16$ for $N_t=0..3$ (Remark 6.3, evaluated). A certified state is accepted at the initial guess by the null-transient slab for every $\Delta t$ and $N_t\ge1$ (Prop. 5.3, proved from the stopping tests).
- Stage 2: with element-block Jacobi, two of three rows of $c_wP_J^{-1}G_\theta$ vanish in the toy (C16, Remark 8.13). With the exact Schur complement, GMRES converges in two iterations (Prop. 8.12, proved; C15).
- T7 Prop. 3.2 and 3.3 (merged): the Jacobian of a pipe is block tridiagonal with blocks of size $m(N+1)$ per time stage, and a network with junctions, volume nodes and global scalars is solved by one line solve per pipe and border column plus a Schur complement of the size of the border; checked against a dense solve to $3\times10^{-15}$. `precond::BlockLine` is merged (#60).
- D21, D22, D24 §2, §4 and §6.

## Decision

### 1. Q1: the continuation algorithm is decided by measurement in WP-SS

- D24 §4 stands. The default of the steady-state driver remains the current PTC form until the comparison exists.
- **Algorithm 4.8 is the third candidate of that comparison**, next to the wrapper form with `inner_iterations` 1 and 5. WP-SS (#88) implements it and reports, for its closed-loop acceptance case from rest and at two resolutions: the final status, pseudo-steps, Newton iterations, residual evaluations, Krylov iterations and rejected steps of each candidate. The decision authority then decides the default.
- Decided now, because it does not depend on that comparison: every candidate uses the pseudo-mass diag(T/U) of D17, the D17 scaling of the shifted problem, and the stopping statuses and the certificate of D24 §6. T8 requirements R3 and R4 are requirements on the Algorithm 4.8 candidate; R5 and R6 hold for every candidate.
- No preference is recorded from the toy problem. The reason is the missing counterpart: the chapter has no run of the wrapper form on that problem.

### 2. Q2: slab size of the null transient

- **The slab size of record is the convective one of the state itself:** $\Delta t_c=\min_e\Delta s_e/\max_k\lvert u_k\rvert_e$, the smallest transit time of an element, taken over the elements with flow at the certified state. Time degree: the one of the transient solver in that model. No number is chosen by hand; the rule is of the same kind as the D17 scaling.
- The duration stays that of D21 §4.4.
- **Reported with the result:** $\Delta t_c$, $N_t$, the largest visible real growth rate $z^*_{N_t}/\Delta t_c$, the duration, the number of slabs, the number of initial-guess returns, and the largest drift of every class P and class C quantity relative to one tenth of its tolerance.
- **Stated with the claim:** growth rates above $z^*_{N_t}/\Delta t_c$ are not tested by the null transient; the scheme damps them at this slab size.
- A transient analysis that starts from the state (L8) with a first slab shorter than $\Delta t_c$ repeats the null transient at its own slab size.
- By Prop. 5.3 of T8 a stable certified state is accepted at the initial guess in every slab, so the cost is one residual evaluation per slab.

### 3. Q3: staged calibration is the algorithm of record

- **Algorithm 8.7 is the algorithm of record for D22:** stage 1 with the parameters frozen, stage 2 as Newton solves of the bordered system without pseudo-time, with the target path as the fallback.
- D22 is read as follows: the compared state is a root of the full steady residual including the class C equations, certified under D24 §6. How it is reached is a path in the sense of D24 §2 and cannot change what is accepted. Calibration parameters remain unknowns of the KINSOL system in stage 2; nothing is tuned by hand.
- The simultaneous variant may be offered as an option. It is reported when used and is subject to the same certificate. It is not the default, because Remark 8.6 shows that nothing in T8 beyond Prop. 4.1 covers a continuation with active calibration rows.
- Each class C pair is declared with parameter, target functional, non-zero magnitude and expected sign (T8 R7). The identifiers are those of ADR 0028.
- Parameters are not constrained in the solve. Admissibility is evaluated afterwards (ADR 0028). The uncalibrated error $y_0-\bar y$ of stage 1 is reported.

### 4. Q4: stage 2 uses the line solve with borders

- **The field solves of stage 2 use the exact line solve of T7 Prop. 3.2 with the borders of Prop. 3.3, applied to the unshifted steady Jacobian:** block tridiagonal per pipe with blocks of size $m(N+1)$; junction, volume-node and global unknowns, the level border of a closed loop and one element of every ring in the border; a dense Schur complement of the size of the border. For a one-dimensional network this is a direct factorization.
- $\tilde\Sigma$ of Prop. 8.12 is computed from $p$ such solves at the stage 1 state and kept fixed in stage 2.
- The same solve is used for the last pseudo-steps, when the step drops the shift (Algorithm 4.8 step 2).
- Reported by WP-SS: the smallest pivot of each pipe factorization and of the Schur complement relative to its block norm, and the Krylov iterations per Newton iteration in stage 2.
- If a pipe block is singular while the full system is regular (a stagnant branch, T8 Remark 3.5), the driver moves elements of that pipe to the border; a singular Schur complement is the rank failure of Decision 5.
- This closes the requirement that T8 Remark 8.13 places on T7. No new theory chapter is needed. T8 states it in R10 and Q4.

### 5. Q5: pressurizer at M2

- **The count of T8 Remark 3.5(3) is the design of record for M2:** the node state is prescribed by the pressure (A3) and the water volume (E4) at saturation, both class I in D21; the surge-line flow equation is replaced by one border pair (multiplier: mass exchange with the node; equation: the prescribed state).
- It is an argument, not a proof for the n-phase model. **WP-SS provides the rank check and WP-S2 runs it on the model:** the singular values of the D17-scaled bordered steady Jacobian at the stage 1 state. Reported: $\sigma_{\min}/\sigma_{\max}$ and the unknowns with the largest components in the singular vector of $\sigma_{\min}$.
- The model is rank deficient, and the gate cannot be evaluated, if a pivot is zero or not finite or if $\sigma_{\min}\le\gamma_n\,\sigma_{\max}$, with $\gamma_n$ of D17. This is the round-off level of the scaled matrix, not a chosen threshold. Every other value is reported and not judged (D16).
- If the check fails, the count is wrong for the model. The question returns to the decision authority with the singular vector.

### 6. Q6: Kelley and Keyes

- **T8's treatment is accepted.** Theorem 4.3 stays labelled as cited through a secondary source that was read (ICASE Report 98-24 §2.1), with the primary source not read, and without any claim that it covers Algorithm 4.8 or the wrapper.
- D24 §4 continues to apply to every document of the project: none states that a published convergence analysis covers the implemented continuation. The guarantees that may be claimed are T8 Props. 4.1, 4.2 and 4.4 and the stall detection.
- **Reading the paper is not a precondition for T8, WP-SS, M1 or M2.** Acceptance of a steady state rests on the certificate of D24 §6, which is evaluated at the state and does not depend on a convergence theory.
- If the paper becomes available, T8 gets an addendum that compares its hypotheses with the implemented form. The same holds for the other sources T8 lists as not read.

## Alternatives considered

- **Adopt Algorithm 4.8 as the default now.** Rejected: one toy problem, no KINSOL, no comparison with the form it would replace. D24 §4 asks for the measurement.
- **Null-transient slab size of the transient runs that follow** (T8 Remark 6.4(ii)). Not adopted as the rule of record, because the gates M1 and M2 have no following transient; kept as the additional requirement for L8.
- **Acoustic slab size** $\Delta s/c$. Rejected as the rule of record: at the Mach numbers of the loop it multiplies the number of slabs by the inverse Mach number, and the instabilities a steady plant state can have (density waves, natural circulation, thermal lag) are on the transit time scale. The untested range is stated with the claim instead.
- **A hand-chosen slab size or number of slabs.** Excluded by D16.
- **Simultaneous calibration as the algorithm of record.** Rejected, see Decision 3. In the toy it reached the root with 65 Newton iterations, against 42 for stage 2 alone plus those of stage 1; that is recorded and may be revisited with WP-SS data.
- **Calibration by integrating controllers.** Excluded by D22.
- **Stage 2 with the shift-aware element preconditioner at very large $\Delta\tau$.** Rejected: Remark 8.13 gives the reason it fails, and the sensitivity of a flow to a loss coefficient is global.
- **A new multilevel preconditioner for the steady Jacobian.** Not needed for a one-dimensional network, where the bordered line solve is direct.
- **A hand-chosen rank tolerance.** Excluded by D16.

## Consequences

- **PR #123** changes: §10 records these decisions in place of the open questions; R4 names Algorithm 4.8 as a candidate and states what holds for every candidate; Remark 6.4(ii) and R11 state the slab size $\Delta t_c$ and the reported quantities; Remark 8.13, R10 and Q4 name the bordered line solve; Remark 3.5(3) and R9 state the rank criterion; the reference to ADR 0024 is joined by this record. The chapter should also state $\lvert R_{N_t,N_t+1}(z)\rvert>1$ for complex $z$, which Remark 6.4 leaves unmapped; this is a follow-up and does not block the merge.
- **WP-SS (#88)** implements Algorithm 8.7 with the bordered line solve, the three continuation candidates with the report of Decision 1, the null-transient driver of Decision 2 and the rank check of Decision 5.
- **`app/apr1400/validation/steady-state.md` §4.4** states the slab size of the null transient.
- **`docs/roadmap-dcd-steady.md`** needs no new work package.
- PLAN.md §3b lists T8 when PR #123 is merged (ADR 0022).
