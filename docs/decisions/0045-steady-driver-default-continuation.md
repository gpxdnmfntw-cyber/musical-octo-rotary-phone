# 0045. Steady-state driver: conformance of the continuation candidates and the rule that sets the default

Status: Accepted

Source: issue #88 (decision request on the default continuation), PR #145, review 6384009116 item B2

Summary: **The default continuation of `stdg::steady` is set by the corrected comparison table, by a rule fixed here.** A candidate of the D26 §1 comparison recomputes the D17 scaling of the shifted problem and the pseudo-mass diag(T/U) at every pseudo-step; the wrapper rows measured in PR #145 at `1cd1d7f` froze both at the start state and are not candidates. On the rerun (closed loop from rest, N = 3, K = 10 and 20): Algorithm 4.8 becomes the default if it is `certified` at both resolutions, unless a conforming wrapper candidate is also `certified` at both and needs no more residual evaluations and no more Krylov iterations at both; if Algorithm 4.8 is not certified at both, the table returns to the decision authority. Until the table exists the default stays `wrapper` (D24 §4). No change to `stdg/solver`. ADR 0045.

## Context

- D24 §4 keeps the current PTC form as the default until WP-SS has measured the alternatives. D26 §1 names three candidates (the wrapper form with `inner_iterations` 1 and 5, and T8 Algorithm 4.8), the case and the figures to report, and decides that "every candidate uses the pseudo-mass diag(T/U) of D17, the D17 scaling of the shifted problem, and the stopping statuses and the certificate of D24 §6". T8 R2 (PR #123): "T is recomputed at every pseudo-step from |J|U, as D17 prescribes".
- PR #145 at `1cd1d7f` reports: both wrapper candidates fail at 200 pseudo-steps at K = 10 and 20; Algorithm 4.8 is certified in 40 and 47 pseudo-steps (145 and 173 Newton iterations, 185 and 220 residual evaluations, 202 and 246 Krylov iterations). It asks for Algorithm 4.8 as the default.
- Review item B2: `Impl::wrapper` makes one `KinsolSolver::solve` with `PtcMode::only`, and the wrapper evaluates the `scaling` hook and `ptc_mass` once per `solve`. All 200 pseudo-steps therefore ran with the unshifted scaling and the mass of the state at rest. `docs/steady.md` §3 of the PR says so ("mass diag(T/U) at the start state"); the comment on #88 says the opposite.
- Scales taken from the initial state are the failure that D17 rejects in its Context. The measured failure of the wrapper rows can therefore not be attributed to its step law (SER, T8 Remark 4.6) until the two are separated. The author is rerunning the table.
- Acceptance is the certificate (D24 §6). The default is a path in the sense of D24 §2: it cannot change which state is accepted.

## Decision

1. **Conformance.** In the steady-state driver a candidate computes, at every pseudo-step and at the state u_k of that step, the D17 scaling of the shifted problem and the pseudo-mass diag(T/U). A run with either frozen is not a candidate of D26 §1. The reading that the frozen wrapper is "the current form" of D24 §4 (option (b) of review item B2) is rejected: D26 §1 was decided so that the candidates differ in the step law and the inner solve only.
2. **The wrapper candidates are rerun in conforming form** (option (a) of B2): SER and the rejection rule with the `PtcOptions` defaults, `inner_iterations` 1 and 5, one KINSOL call per pseudo-step, exit test of D24 §1 on the unshifted residual, then the certificate. A wrapper run that ends at `max_steps` is repeated once with the cap lifted, and that row is the one compared; no cap decides the comparison.
3. **Rule for the default**, applied to the rerun table (closed loop of `tests/steady` from rest, N = 3, K = 10 and 20, all three candidates conforming):
   - (a) Algorithm 4.8 is `certified` at both resolutions, and no wrapper candidate is `certified` at both with residual evaluations and Krylov iterations each not above those of Algorithm 4.8 at both resolutions: **`Continuation::algorithm_4_8` is the default.** The author changes the default with the table; no further ruling is needed.
   - (b) A wrapper candidate is `certified` at both resolutions and needs no more residual evaluations and no more Krylov iterations than Algorithm 4.8 at both: the default stays `wrapper` with that `inner_iterations`.
   - (c) Algorithm 4.8 is not `certified` at both resolutions: the default stays `wrapper` and the table returns to the decision authority.
4. **Why the burden is on the wrapper.** The constants of Algorithm 4.8 are derived or KINSOL defaults (T8 Remark 4.5) and its stall test is KINSOL's `scsteptol`; the wrapper form has ten chosen path parameters (T8 Remark 4.7). T8 §4.2 names Props. 4.1, 4.2 and 4.4 and the stall detection as the guarantees of Algorithm 4.8 and derives its step law from Prop. 4.4; for SER it has one numerical observation (Remark 4.6) and no derivation. With equal reach, the form without chosen numbers is preferred unless the other is at least as cheap in both cost figures. Residual evaluations and Krylov iterations are the cost figures; pseudo-steps and Newton iterations are reported and not compared.
5. **Until the table exists** the default stays `wrapper` (D24 §4) and the tests name their continuation. PR #145 is not held by this ruling beyond its review item B2.
6. **Documents.** The statement on #88 that every candidate used the scaling of the shifted problem is corrected, as are the PR description and `docs/steady.md` §3. The rows at `1cd1d7f` may stay in the document, labelled "frozen scaling, not a D26 candidate". The failure of a wrapper run is attributed to SER only if the conforming run shows it; the statement on 20000 steps is measured again or removed.
7. **Scope.** This concerns `ContinuationOptions::method` of `stdg::steady` only. The wrapper option stays available and is reported when used (D24 §2). `march()` and its `ptc_retry` (D24 §3) are unchanged: for a slab, D17 defines the scaling once per slab from the canonical predictor, so the PTC of `stdg/solver` conforms there.

## Alternatives considered

- **Algorithm 4.8 as the default now.** Rejected: the comparison behind the request is not the one D26 §1 defined.
- **Accept the frozen wrapper as the current form and rule on the table as measured.** Rejected, see Decision 1.
- **Defer without a rule.** Rejected: it would cost a second ruling round (D41 §2); the rule above lets the table decide.
- **A weighted cost of the counts, or a threshold on pseudo-steps.** Rejected: a weight or a threshold would be a chosen number (D16).

## Consequences

- PR #145: fix B2 by option (a), rerun the table, apply Decision 3 and state which case held.
- D24 §4 and D26 §1 are closed for the steady-state driver by the outcome (a) or (b); in case (c) they stay open.
- If WP-S1 or WP-S2 find a plant case that the default does not certify from its start state, the question returns with that case.
