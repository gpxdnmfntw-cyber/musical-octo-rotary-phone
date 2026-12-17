# 0078. Production profile: N_p = 1 until the remaining WP-PERF items are measured, and the order of those items

Status: Accepted

Source: issue #154 (WP-PERF report of 2026-12-17), PR #164, ADR 0052 §2.2, §3 and §8 with the user decisions of 2026-12-17 (25 Hz frame, typical PC and laptop, one core), ADR 0077

Summary: **By the rule of ADR 0052 §2.2 the production degree is the largest one that meets the frame targets, and on today's numbers that is N_p = 1; it is provisional and an input, never a constant in the code.** With the preconditioner and T held, a slab of the APR1400 primary network costs 11, 28 and 63 ms at a 50 ms step for N = 1, 2, 3 on a loaded shared core and a start state with a jump at every node; the targets are 20 ms mean and 40 ms worst per 40 ms frame. The target is not relaxed: the user's order of relaxing applies after the optimization, and three items are still open. WP-PERF next measures a smooth-data scenario at the 40 ms frame, then makes the frame path allocation-free with low-rank face couplings, then the τ-decoupled blocks; the rule is applied again after each. ADR 0078.

## Context

- ADR 0052 §2.2: N_p = 2 "is an initial value … not a result"; after the first WP-PERF items the value is fixed by the rule "the largest N_p that meets §3 on the target hardware". User decisions (PR #163): frame 40 ms, mean at most 20 ms and worst at most 40 ms on one core of a typical PC or laptop; if the target is missed after optimization, N_p goes to 1 first, then the factors are relaxed and reported as relaxed.
- PR #164, `primary.net` (121 elements, single phase, stiffened-gas water, no friction, no heat, pump placeholders), held P and T, wall time per slab: 11.0, 28.3, 63.0 ms at Δt = 50 ms and 15.8, 37.0, 90.1 ms at 100 ms for N = 1, 2, 3; real-time factors 0.16, 0.37, 0.90 at 100 ms. No run at 40 ms. The start state is not a steady state, so every slab is a disturbed one: about 6 Newton iterations where ADR 0052 E2 measured 1 to 2 with smooth data. The host is a shared container under load; ADR 0052 calls it a conservative proxy, as an expectation and not a measurement.
- Issue #159 item 2: 183 heap allocations per residual and 164 per Jacobian in the network path; face couplings stored dense at rank 75 where the true rank is m (N+1) = 15, about three times the line-factorization work; `port_flux_coupling` recomputed once per component.
- Not in any of these figures: friction, heat terms, an EOS without closed forms, the homologous pump. They are the pieces of ADR 0068.
- No computation was run for this record.

## Decision

1. **N_p = 1 is the default of the production profile from now on.** Reason: at the step nearest to the frame, only N = 1 is under the 20 ms mean (11 ms); N = 2 is under the 40 ms worst case but over the mean (28 ms). N_p stays an input of the profile; the harness keeps reporting N = 1, 2, 3.
2. **Provisional.** The rule of ADR 0052 §2.2 is applied again, by WP-PERF in a comment on issue #154, after each item of §4 below, on the reference core once it is declared. A change of the default is recorded by the decision authority from that comment; raising it needs the mean and the worst case of the scenario set, not one case.
3. **The target is not relaxed.** The relaxing order of ADR 0052 belongs to the state after the optimization.
4. **Order of the remaining work of WP-PERF.**
   1. *Scenarios at the frame step.* `bench_perf_network` gets Δt = 40 ms and a smooth-data scenario: the network marched to a consistent flowing state, then a null transient and a ramp of the pump head of 10 % over one second. Reported per degree: wall time per frame (mean and worst), Newton and Krylov counts, set-ups and budget refreshes per frame, and the count of ADR 0077 §2.4. This comes first because it costs little and decides how much of the gap is the scenario.
   2. *Item 5 with the cheap structural items.* No allocation in the frame path (a test like `test_cheb_noalloc` for the slab and the network), face couplings at their true rank, one port-flux coupling per port. The first is a requirement of ADR 0052 §5 whatever it gains.
   3. *Item 4, τ-decoupled blocks.* A design brief first (D41): it changes the quality of the preconditioner, so it reports Krylov counts as well as set-up cost.
   4. *The refresh spread pipe by pipe*, if the worst frame is still a refresh.
   5. *Item 6* last.
   The reference laptop-class machine is declared with step 1, and every later figure is given on it.
5. **Cost of the M1 pieces.** Each pull request of ADR 0068 adds its cost per residual and per Jacobian to the harness, so that the frame cost of the M1 model is known before WP-RT starts.
6. **Accuracy of N_p = 1.** As ADR 0052 §2.4 says, the offline tool reports the differences of the class P quantities between the production discretization and the verification profile. No acceptance figure is attached to the production degree here.

## Alternatives considered

- **Keep N_p = 2 as the default until the open items land.** Rejected: the rule exists, and a default that misses the mean target on the only network measurement would make every RT1 number a miss by construction.
- **Relax the mean factor now.** Rejected (item 3).
- **Decide on the 100 ms figures.** Rejected: the frame is 40 ms; the 50 ms rows are the nearest measured.
- **Start with the τ-decoupled blocks.** Rejected as the first step: the largest unknown is the Newton count on smooth data, and measuring it needs no change to a kernel.

## Consequences

- Issue #154: the order of item 4 replaces "items 4 and 5 and the smooth-data scenario remain".
- WP-OFFLINE (#155) and WP-RT (#157): packages and snapshots are built for the degree of the profile, so nothing is tied to 1 or 2.
- ADR 0052 §2.2 is read with item 1.
