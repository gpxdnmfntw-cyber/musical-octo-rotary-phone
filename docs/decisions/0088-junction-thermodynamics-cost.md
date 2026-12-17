# 0088. Junction thermodynamics: the local iterations stop at their acceptance test now, and the frame path gets offline Chebyshev maps with a fixed operation count

Status: Accepted

Source: PR #153 (WP-S1, head `4bd91fe`; figures reported by its author to the decision authority on 2026-12-17, not yet posted on the pull request), issue #125 (WP-EOS1, P6), ADR 0052 §4, §7 and §8, ADR 0053 §2 and §4.5, ADR 0063 §4 and §5, ADR 0068 §1 and §4, `include/stdg/jct/generic_thermo.hpp` and `include/stdg/jct/network.hpp` at `dde4350`; user requirements of 2026-12-17 (real time, Chebyshev throughout, offline whenever possible, KINSOL defaults, no ad hoc gates)

Summary: **Two fixes with two owners. Now, for the offline M1 solve: a new item of WP-JCT (J1, risk R2, before P6 and independent of it) makes every local iteration of the port thermodynamics and of the star solve stop at the first iterate that passes its own round-off acceptance test, evaluates the static state of a port once, and starts each map from the state the residual already holds; acceptance, tolerances and results at the accepted level are unchanged. For the frame path: every thermodynamic map is a Chebyshev series built offline in the variables in which it is called, so that an evaluation has no inner iteration and a fixed operation count; this is a new package of the EOS chain (WP-EOS2, after #125 and with the (A)/(B) choice) plus a second jct item (J2).** Of option 2, reuse inside one residual and starts that are functions of the residual's argument are allowed and are part of J1; a start or cache carried from one residual evaluation to the next is rejected. PR #153 changes no library header. Targets, reported and never asserted by a test: the M1 residual at most 3 s with the trial EOS after J1 (59 s today) and at most 20 ms with the forward maps; on the frame path at most 0.5 µs per forward point and 2 µs per inverse map as initial values, fixed by a rule from counted evaluations. Gate M1 waits for J1 and P6, not for WP-EOS2; RT1 waits for WP-EOS2 and J2. No computation was run for this record. ADR 0088.

## Context

### Reported measurements

From the author of PR #153, on the APR1400 M1 model (2351 unknowns, Release, trial EOS = candidate (B) on table format v1, `data/eos/if97_surrogate_B.txt`). They are quoted as reported; the decision authority did not rerun them.

- One residual takes about 59 s.
- 12 of 12 debugger samples are in `EulerNetwork::eval_node` → `solve_star` → `port_point<dual<2>>` → `density_pk` or `stagnation_pressure` → `GenericThermo::state_ps` or `state_ph` → `newton1` → `WaterEos::internal_energy` → `surrogate_b::helmholtz_eos::inverse_pressure` → `line_walk`. Pipe interiors and the wall slot do not appear.
- Per call: `pressure(ρ, e)` 0.53 ms (it contains the inner solve for T), `temperature` 0.54 ms, `internal_energy(ρ, p)` 0.22 ms, `state_ph` 2.0 ms, the stagnation map 2.3 ms.
- Derived by the author: about 25 000 inverse-map evaluations per residual, far more than the number of ports. Whether `solve_star` or `newton1` end at their limits is being instrumented on PR #153.
- Candidate (A) is forward-evaluable in (ρ, e), but the branch has no loader from a format-v1 table to its `table_view`. That loader is item 2 of issue #125.

### What the code does (read at `dde4350`)

- `EulerNetwork::solve_star` (`network.hpp`) iterates `for (; it < star_max_iterations && best > 0; ++it)` and leaves only when the residual is exactly zero, when no step lowers it, or at 200 iterations. The acceptance test (the round-off test of rows (C) and (M), ADR 0063 §4) is evaluated once, after the loop. A step that does not lower the residual is halved up to 64 times, and each trial is one `port_point<dual<2>>`.
- `GenericThermo::state_ph`, `state_ps`, `stagnation` and `newton1` have the same shape: `best > 0` as loop condition, the round-off test after the loop, up to 30 halvings per step, limit 50.
- Every map starts from the fixed reference density through a start stage, which is itself a `newton1` over `internal_energy(ρ, p)` plus one forward point per step. `stagnation_pressure` computes the static state by `state_ph` again, although `port_point` already asked for it.
- `generic_thermo.hpp` states "No warm start: every map is a function of its arguments only", with ADR 0053 §4.5 and ADR 0063 §5 as the reason.

**Candidate explanation, derived from the code and not measured.** With a closed-form EOS the residual of a local iteration reaches exact zero or stagnates after one or two steps, and a failed line search costs nanoseconds. With an EOS whose maps are themselves iterated to a round-off test, the residual of the outer iteration is noisy at that level: it rarely reaches exact zero, so every solve ends with a full failed line search, about 50 halvings until the step vanishes in floating point, each a `port_point` of two or three maps of about 2 ms. That is about 0.25 s per port point, and a few hundred port points give the order of the 59 s. The instrumentation of PR #153 confirms or refutes this: it is confirmed if most `port_point` evaluations of a star solve come after the first iterate that passes the acceptance test.

### What earlier records already say

- ADR 0052 §7: an inner iteration in the frame path needs a counted bound and a defined result at the bound; the cost per evaluation and the bound are criteria of the (A)/(B) decision. §4.3: budgets are counted, not timed. §8: performance figures are reported and never fail a run.
- ADR 0053 §2: everything that iterates without a bound or depends only on the plant model is done offline. EOS tables are already offline products.
- ADR 0063 §5: the start of the star solve is the star state of the previous slab end and is part of the state. §4: limits are path parameters and cannot change what is accepted.
- ADR 0068 §4.3: whether the inverse maps become offline Chebyshev surrogates "is decided with the (A)/(B) choice and the cost figures of WP-PERF. Nothing waits for that." §4.4: trial solves use the adapter on the integration branch; the gate uses the EOS of P6. §1: P6 is WP-EOS1 (#125) with the L2 gate.
- Issue #125 excludes changes of the table layout; a new layout needs a new format version (D35).

## Decision

### 1. Two problems, not one

1. **Wasted evaluations in the local iterations** (jct). The loops run past their own acceptance test and pay a failed line search at the end. This is independent of the EOS and is fixed in `stdg::jct`.
2. **The cost of one evaluation** (EOS). A forward point of candidate (B) costs 0.5 ms because it solves for T, and each inverse map nests further iterations around it. No reordering of jct loops brings that to the frame budget. This is fixed by maps that are evaluated, not solved.

Item 1 is what the offline M1 solve needs now. Item 2 is what the frame path needs. Neither replaces the other.

### 2. J1: the local iterations (new item of WP-JCT, now)

Owner: the owner of `jct/generic_thermo.hpp` and `jct/network.hpp` (WP-JCT, as for P1). A new issue and pull request, risk R2, chain M1, on the integration branch. It depends on nothing and starts now.

1. **Stop at acceptance.** In `solve_star` and in every loop of `GenericThermo`, the round-off test that is applied after the loop today is evaluated at each iterate, and the loop ends at the first iterate that passes. The test, its level and the limits are unchanged, so the set of accepted results is unchanged (D16, ADR 0063 §4). What changes is that no work is done on an iterate that is already accepted. A solve that does not pass still ends as today (no improving step, or the limit) and is `inadmissible`.
2. **One static state per port point.** `port_point` obtains the static state (ρ, e, c², T, s at (p, h)) once and passes it to the maps that need it. `stagnation_pressure` does not solve `state_ph` again.
3. **Starts from what the residual holds.** A map may take a start value as an argument. Allowed starts are functions of the argument of the current residual evaluation only: the trace state of the port (ρ and e of the pipe end are valid points of the EOS), the node state, the slab-start star state (ADR 0063 §5), and inside one star solve the result of the same map at the previous inner iterate. The start stage from the reference density stays as the fallback when the given start is not admissible. The residual remains a function of its argument: two evaluations at the same state give the same bits, in any order.
4. **Counters** (ADR 0063 §4, extended): per residual, the number of `port_point` evaluations, of star solves, of map evaluations by kind, of forward EOS points, of failed line searches, of solves at a limit; mean and largest iteration counts. The steady driver and `NetworkStepper` report them.
5. **Tests.** With a closed-form EOS: results unchanged within the round-off level of the acceptance test; the identity "`port_point` evaluations of a star solve = accepted steps + rejected trials + 1" holds; a solve started at its own solution takes zero steps. No test asserts a time or a tuned count.
6. `docs/solver.md` and the header comment of `generic_thermo.hpp` are updated: "No warm start" becomes the rule of item 3 and of §3.

### 3. Option 2 of PR #153 (warm start and caching), ruled in parts

| Part | Ruling |
|---|---|
| Reuse of a result inside one residual evaluation when the arguments are the same (the static state of a port point, §2.2) | Allowed. It removes repeated work and changes no value. Part of J1. |
| A start taken from the state the residual is evaluated at (§2.3) | Allowed. Part of J1. |
| A start or a cached result carried from one residual evaluation to the next (per-port cache across Newton iterates, line-search trials or J v products) | Rejected, also as an interim. The residual would depend on the order of earlier evaluations: a finite-difference J v and a line search would compare values computed with different starts, a run would not be reproducible bit for bit from a restart snapshot (ADR 0053 §4.5), and the hidden state would have to be written with every snapshot (ADR 0063 §5). The only history that is allowed is the slab-start star state, which is state. |
| A cache keyed on rounded arguments, or any tolerance on "the same" arguments | Rejected (D16). |

So option 2 is allowed as an interim only in the form of J1, and J1 is not interim: it stays when the forward maps arrive, because the star solve remains an iteration.

### 4. PR #153

1. It changes no header of `stdg::jct` and carries no cache (the precedent of ADR 0083: library edits go to the pull request of the owner).
2. It posts the instrumentation it is collecting as a comment: per residual, the counts of §2.4 as far as they exist today, and the split of `port_point` evaluations before and after the first accepted iterate. This does not block J1; it decides whether the candidate explanation above is recorded as the cause.
3. After J1 is merged it repeats the 59 s measurement on the same host and build and reports the figures of §7.1. Trial solves of M1 continue with the trial EOS (ADR 0068 §4.4).

### 5. The frame path: maps that are evaluated, not solved

Requirement of the production profile (ADR 0052), binding for the EOS chain and for jct:

1. **Forward point.** p, its partials, T and s at (ρ, e) are Chebyshev series evaluations with exact coefficient derivatives (D4, D15), without an inner iteration. Candidate (A) has this form. Candidate (B) as it is does not: it qualifies for the frame path only with an offline series for T(ρ, e) under item 3. This is a criterion of the (A)/(B) decision, which stays with P6 and the L2 gate and is not taken here.
2. **Inverse maps.** For each pair of variables in which the junctions and boundary statements call the EOS, a Chebyshev series built offline from the same IF97 source as the forward table, phase-wise, with the patch layout, extension pieces and status of the format (D19, D34, D35):

   | Called as | Series |
   |---|---|
   | (ρ, p) | e |
   | (p, h) | ρ, s (hence e, T) |
   | (p, s) | ρ, h |
   | (h, s) | p (the stagnation pressure p₀ = p(H, s)) |
   | (p, T) | ρ (reservoir, outflow and massflow statements, issue #182) |

3. **Consistency by a fixed number of steps.** A separately fitted inverse is not the exact inverse of the forward series. The online map is the inverse series as start, followed by exactly n Newton steps on the forward point, n a path parameter stored in the table. n is not chosen by hand: the offline tool sets it to the smallest count for which the round-off acceptance test of `GenericThermo` passes at every check vector of the table, and writes it with the evidence. The acceptance test stays the round-off test of the rows of the forward EOS, as today; a point that fails it is `inadmissible` (recoverable, ADR 0052 §5). An evaluation therefore costs 1 + n forward points, always. Derivatives stay those of the thermodynamic identities at the result.
4. **Offline** (ADR 0053 §2). The series are built by the EOS table tool, are a new version of the table format (the forward tables of v1 unchanged, new sections for the inverse maps, with their own error figures and check vectors; D30 provenance as for v1), and go into the model package (WP-OFFLINE, #155) by identifier and SHA-256.
5. **The star solve stays an iteration** of at most two unknowns per port point with a counted budget, started at the slab-start star state. Its budget is set by WP-RT from the counters of §2.4 (ADR 0052 §4.5, ADR 0063 §4).
6. The verification profile may use the same maps. `GenericThermo` over a forward EOS stays as the reference model of the port-thermodynamics concept and as the oracle of the conformance test of the new maps.

ADR 0068 §4.3 is answered by this section: the inverse maps of the production profile are offline Chebyshev series. "Nothing waits for that" still holds for gate M1.

### 6. Owners and order

| Item | Content | Owner | Risk | Depends on | Needed for |
|---|---|---|---|---|---|
| J1 | §2 | WP-JCT, new issue and pull request | R2 | none | M1 trial solves, gate M1 |
| P4 | §4: instrumentation comment, re-measurement after J1 | WP-S1, PR #153 | R1 | J1 for the re-measurement | gate M1 |
| P6 | unchanged scope of issue #125, including the format-v1 port of candidate (A) (its item 2, the missing loader); the (A)/(B) benchmark additionally reports the figures of §7.2 | WP-EOS1, issue #125 | as labelled | as on #125 | gate M1, the (A)/(B) choice |
| WP-EOS2 | §5.1 to §5.4: forward point without inner iteration for the chosen candidate, the inverse-map series, the format version, the offline tool, check vectors | chain EOS, new issue | R2 | #125 and the (A)/(B) choice | RT1 |
| J2 | a model of the port-thermodynamics concept over the tables of WP-EOS2 (§5.3), conformance test against `GenericThermo` | WP-JCT, new issue | R2 | WP-EOS2, J1 | RT1 |

```
J1 ──────────────┬─ #153 re-measured ── gate M1 (offline, with P6's EOS through GenericThermo)
P6 (#125), (A)/(B) ─┴─ WP-EOS2 ── J2 ── WP-RT ── RT1
```

1. J1 goes first and does not wait for P6.
2. Gate M1 needs J1 and P6. It does not wait for WP-EOS2 or J2: the M1 solve is offline (ADR 0052 §8, "Gate M1 is not stalled"), and an offline solve may iterate as long as it is counted and certified.
3. WP-EOS2 starts when the format-v1 runtimes of #125 are merged. Its design of the inverse-map layout may start earlier as a brief (D41).
4. The lead opens the issues for J1, WP-EOS2 and J2 and adds J1 to the "Depends on" lines of PR #153.

### 7. Acceptance figures

All wall times are reported, with the host, build and counts, and are judged by the decision authority; no test and no CI job fails on a time or on a tuned count (D16, ADR 0052 §8). The merge evidence of every pull request is the hosted `CI ok` (D42).

**7.1 After J1, trial EOS (B), the host and build of the 59 s figure.**

| Quantity | Target |
|---|---|
| One residual of the M1 model (2351 unknowns) | at most 3 s (a factor 20) |
| `port_point` evaluations per star solve | accepted steps + rejected trials + 1, by construction; mean and largest reported |
| Failed line searches after an accepted iterate | 0, by construction |
| Star solves and maps that end at a limit, at any iterate of the M1 solve | counted; 0 at the certified state |
| Split of the residual: junction thermodynamics, pipe interiors, the rest | reported |

The 3 s is the estimate of what remains when only necessary evaluations are made: a few hundred port points, three to five `port_point` evaluations each, about 5 ms per evaluation, plus the pipe interiors at 0.5 ms per forward point. It is not a gate. If the figure is missed, PR #153 posts the split and the counters and the question returns here before more is changed.

**7.2 With the forward maps (WP-EOS2 and J2), one core of the benchmark host of ADR 0052 until WP-PERF declares the reference machine.**

| Quantity | Target |
|---|---|
| Inner iterations in a forward point | 0 |
| Forward points per inverse map | 1 + n, fixed (§5.3) |
| Forward point (p, partials, T, s) | at most 0.5 µs (initial value) |
| Inverse map with its lift | at most 2 µs (initial value) |
| One residual of the M1 model, verification profile | at most 20 ms |
| Thermodynamics per frame, production profile, M1 model | at most half the mean frame budget of ADR 0052 §3, that is 10 ms |

Rule that replaces the two initial values: budget per forward point = 10 ms divided by the counted forward points per frame of the M1 model at N_p, with the counts from the harness of WP-PERF item 1 (which gains the counters of §2.4) and the Newton budget of WP-RT. The initial values assume about 2 × 10⁴ forward points per frame; that count is an estimate of this record, not a measurement.

**Return rule.** If the measured cost of a series evaluation times the counted points per frame exceeds 10 ms, the table returns to the decision authority before J2 is merged. The candidates are then fewer evaluations per frame (port thermodynamics held with the linearization of ADR 0077) and patches of lower degree; neither is decided here.

## Alternatives considered

- **Option 2 as proposed, with a per-port cache across residual evaluations.** Rejected (§3): the residual stops being a function of its argument.
- **Option 3 alone, and M1 waits for it.** Rejected: it puts a new table format and the (A)/(B) choice in front of gate M1, against ADR 0052 §8 and ADR 0068 §4.3, while the larger part of the 59 s is, by the reading of the code, work done after acceptance.
- **Fix the loops inside PR #153.** Rejected: #153 is an R1 leaf package; `network.hpp` and `generic_thermo.hpp` have an owner and an R2 review (ADR 0083).
- **Lower `star_max_iterations`, the halving counts or the map limits.** Rejected: a limit is a path parameter and would be tuned by hand to hide the cost; it also turns solves that would pass into `inadmissible` ports.
- **A looser stop for the inner maps** (a relative tolerance instead of the round-off test). Rejected: a hand-picked tolerance (D16), and it makes the noise of the outer residual larger.
- **Inverse series used as the result, with no Newton step.** Not adopted as the default: the forward and inverse series would disagree by the fit error, and the rows of a node would be evaluated with an EOS that is not one function. It is the case n = 0 of §5.3 and is what the tool produces if the check vectors pass with it.
- **Switch the trial EOS of #153 to candidate (A) now.** Not decided here: the loader is item 2 of #125 and arrives with it. It would lower the cost of a forward point but leaves the loops of §2 as they are.
- **Extend issue #125 by the inverse maps.** Rejected: #125 excludes layout changes, blocks the L2 gate and the (A)/(B) choice, and should close on its present scope.

## Consequences

- New issues, opened by the lead: J1 (WP-JCT, R2, chain M1), WP-EOS2 (chain EOS, R2), J2 (WP-JCT, R2). Issue #154 (WP-PERF) gains the counters of §2.4 in its harness; issue #140 lists WP-EOS2.
- Issue #125 is unchanged in scope; its benchmark reports the cost of a forward point, the inner iteration counts and the figures of §7.2 for both candidates.
- PR #153 gains "Depends on J1", posts its instrumentation, and re-measures after J1.
- `generic_thermo.hpp`: the sentence "No warm start" is replaced by the rule of §2.3 and §3 in the pull request of J1. `InverseLimits` and the options of `solve_star` keep their values.
- ADR 0068 §4.3 is closed by §5. ADR 0052 §7 (row "EOS choice") gets its concrete form in §5.1 and §5.3. ADR 0063 §4 and §5 stand.
- Not measured for this record and still open: the number of port points of the M1 model, the share of evaluations after acceptance, the cost of a format-v1 series evaluation with its jet, and the forward points per frame.
