# 0087. D17 in a pipe network: the node rows stay in the law's fields after the confirmation table of ADR 0064 §6

Status: Accepted

Source: PR #171 (comment 7797937672 of 2026-12-17T06:57Z, head `e881444`), ADR 0064 §2 and §6, ADR 0054, ADR 0052 §3, §4.5 and §6, ADR 0079 §2

Summary: **Grouping (a) stands: the mass and energy rows of a node are rows of the law's mass and energy fields and the critical-flow row is a row of the momentum field, in the slabs and in the steady driver.** The rule of ADR 0064 §6 failed on one case and returned the table: on the blowdown of a vessel with a closed stub (a) needs 1.43 times the Newton iterations of (b), fields of their own per row type (14.0 against 9.8 per slab at Δt = 0.2 s, 6.0 against 4.2 at 0.1 s). On the two marches of a reservoir onto a network at rest (b) needs 2.6 and 3.1 times those of (a) (98 against 37 and 121 against 39 in 14 slabs), and `primary.net` is equal. Every run converges with both. The from-rest pattern is the one of the operator actions of RT1 and of the M1 steady solve, and there (b) is near or above the Newton budget of a frame; the blowdown is a break case, where the speed is reported and is not a target. PR #171 merges as it is. The blowdown at the frame step, with the rows that set B_f and T_f, is measured in WP-ROB item 4 and returns if (a) exceeds the budget there. No computation was run for this record. ADR 0087.

## Context

- ADR 0064 §2 puts the node mass and energy rows into the law's fields. §6 fixes the confirmation: three network cases with (a) and with (b); (a) stands if its Newton count per slab is not larger in any of them; otherwise the table returns before the merge.
- PR #171 at `e881444` implements (a) in `jct::EulerNetwork::residual_groups`. Its author ran (b) in a temporary local build that is not committed. Node rows are per unit volume, as merged with PR #150. The table of comment 7797937672 (GCC 13):

| Case | (a) law's fields | (b) own field per row type |
|---|---|---|
| Blowdown, vessel with closed stub, Δt = 0.2 s (5 slabs) | 14.0 Newton per slab | 9.8 |
| Same, Δt = 0.1 s (10 slabs) | 6.0 | 4.2 |
| `primary.net` from hydrostatic rest, pressurizer +1 bar, Δt = 0.05 s | 3 and 2 Newton | 3 and 2 |
| Reservoir onto a network at rest, tee march of `test_jct_split` (14 slabs) | 37 Newton in total | 98 |
| Same, manifold march (14 slabs) | 39 Newton in total | 121 |

- All runs converge. The blowdown error is 2.34e-11 with (a) and 2.46e-11 with (b) at 5 slabs.
- ADR 0064 quotes the per-node grouping of ADR 0017, as merged with PR #150, at 15 and 4 Newton per slab on the blowdown.
- The fourth and fifth rows stand for the first case of ADR 0064 §6. The author states that the tee march is the closest existing case and not exactly "a reservoir opened onto a pipe at rest through a node".
- Derived from the table, not measured separately: the ratio (a)/(b) on the blowdown is 1.43 at both steps; the ratio (b)/(a) is 2.6 on the tee and 3.1 on the manifold; the means per slab are 2.6 and 2.8 with (a), 7.0 and 8.6 with (b).
- ADR 0052 §3: RT1 (pump trips, reactor trip, a valve stroke, a step in heat removal) is a required target with no `degraded` frame; RT3 (breaks) always returns and its speed is reported. §4.5: the initial budget of the production profile is 8 Newton iterations per attempt. The frame is 40 ms.
- ADR 0079 §2 gives the steady driver the same fields, with the node rows in the law's fields.
- Not reported: the largest Newton count of a single slab, the backtracks, any run at the 40 ms frame, and why (a) loses on the blowdown.

## Decision

1. **(a) stands.** ADR 0064 §2 and §3 are confirmed. (b) does not replace it and no third grouping is adopted.
2. **Reasons.**
   - *The rule of ADR 0064 §6 decided when the table returns, not what the answer is.* The table has evidence in both directions, and the larger factor is against (b).
   - *Production profile.* An operator action on a quiet network is the from-rest pattern. With (b) the mean of the manifold march, 8.6 Newton per slab, is above the initial budget of 8, so at least one slab of it has more than 8 iterations; the tee march has a mean of 7.0. With (a) the means are 2.6 and 2.8. These are counts of verification runs at the steps of the tests, not frames of the production profile. On the blowdown, at a step of 0.2 s (five frames) both groupings are above 8 in the mean, and at 0.1 s both are below. In the means of the measured cases (b) therefore brings no blowdown case under the budget and brings the from-rest marches to it or over it. The class that carries the target (RT1) is the one where (a) wins; the class where (a) loses (a break) reports its speed.
   - *Steady driver.* The M1 solve starts from rest or with a local source, which is the from-rest pattern. ADR 0079 §2 stands as written.
   - *Mechanism.* ADR 0064 §2: a row type that is in balance at the predictor has B = 0 and sits at the floor as a field of its own. The two marches from rest agree with that. The table does not contradict it for the blowdown; it shows that it is not the only effect.
3. **What is accepted with (a), stated.**
   - On the blowdown (a) costs 1.43 times (b). At Δt = 0.1 s it is also above the per-node grouping that it replaces (6.0 against 4). The per-node grouping is not kept: it is the grouping of ADR 0017, which ADR 0054 retires for the stall of rows at the floor.
   - The cause of the blowdown loss is not known. ADR 0064 §6 names a candidate: B_f/T_f is a ratio of maxima over pipe rows and node rows per unit volume, which are rows of different kinds. This is a candidate and not a finding.
   - The (b) column cannot be reproduced from a commit.
4. **PR #171 changes nothing.** It merges at `e881444`, or at a later head that only merges the integration branch, when its hosted run is green (ADR 0042). The table is recorded here; it is not added to the pull request.
5. **The pull request of ADR 0079** uses (a) and runs no (b) column. Its own return rule (ADR 0079 §8) is unchanged.
6. **Follow-up, non-blocking, in WP-ROB item 4 (issue #156, the operator-action test set).** The blowdown of the vessel with the closed stub and one case of a reservoir opened onto a network at rest are run at the 40 ms frame with the production budgets. Reported per case: Newton iterations per frame (mean and largest), backtracks, the level of ADR 0052 §5 reached, and for the mass and the energy field whether a node row or a pipe row attains B_f and T_f. A comparison build of (b) stays local to that test; the library gets no switch.
7. **Return rule.** If, in the set of item 6, a frame with (a) ends its level-0 attempt at the Newton budget, the table returns to the decision authority before WP-ROB item 4 merges. The question is then the normalisation of the node rows, with (b) as one of the candidates.

## Alternatives considered

- **(b) replaces (a).** Rejected: it costs 2.6 and 3.1 times on the from-rest pattern, which is the pattern of RT1 and of the steady solve, to gain 1.43 on a break case.
- **A grouping by case** ((b) when a node drives the transient, (a) otherwise). Rejected: the grouping would depend on the state through a criterion chosen by hand (D16), and one measured case does not support a criterion.
- **Change the normalisation of the node rows now.** Not decided: no measurement supports a specific normalisation. Item 6 collects it.
- **Hold PR #171 until the blowdown is diagnosed.** Rejected: every run converges and the error is unchanged, so the open point is a cost on one case. #171 blocks the pull request of ADR 0079, which blocks the M1 gate report.
- **Commit (b) as an option of `residual_groups`.** Rejected: a second grouping in the library is a second definition of the acceptance scale.

## Consequences

- PR #171: label `state:ready-to-merge`; no change.
- ADR 0064 §6 is closed by this record. `docs/jct.md` as changed by PR #171 (the "provisional" paragraph replaced) is correct.
- Issue #156 gains the two cases and the return rule of items 6 and 7.
