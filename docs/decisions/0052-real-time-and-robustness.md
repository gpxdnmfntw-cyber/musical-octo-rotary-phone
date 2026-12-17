# 0052. Real time and robustness: the production profile, counted budgets, the fallback chain and the milestones RT1 to RT3

Status: Accepted

Source: user requirement of 2026-12-17 ("This is a physic solver for a simulator so we need speed for realtime and robustness for user experience."); user decisions of 2026-12-17 on the targets (§3: hardware "Typical PC and laptop"; frame "25 Hz"; breaks "Always returns, speed reported"; a missed RT2 "Relax the target"); measurements below; PRs #145, #148, #150; issues #91, #108, #139

Summary: **stdg is the solver of a simulator: wall-clock speed and a step that always returns are requirements of the same rank as accuracy.** Two named profiles of one code: *verification* (the gates, unchanged: D16, D24, D29, Δt ∝ h, design orders) and *production* (fixed frame, degree and budgets set for speed). Targets, by user decision on one core of a typical PC or laptop: frame 40 ms (25 Hz); mean wall time per frame at most half the frame, worst case at most one frame; RT1 for the M1 model, RT2 for the M2 model, RT3 (breaks, two-phase primary) always returns with its speed reported. A budget is a counted resource limit (iterations, evaluations, factorizations), never a tolerance and never the wall clock: it cannot make an iterate `converged` (D16 and D24 stand), and a run is reproducible. Every frame returns an admissible state with a status, through a fixed chain: budgeted Newton with a lagged preconditioner, refresh, low-order rows, binary subdivision, and a terminal linearized step cut to the admissible set, which is accepted as `degraded` and counted. No pseudo-transient retry, no round-off level and no steady solve in a frame. Measured today: the APR1400 primary network (121 elements, single phase, no heat structures) costs about 33, 110, 440 and 1000 ms per slab for N = 1, 2, 3, 4, whatever the step, against a mean budget of 20 ms: no degree meets the 40 ms frame on the code as it is. About two thirds of a slab is Jacobian assembly and factorization and the residual is under 2 %, so keeping the factorization across frames is mandatory, not an optimization. Serial (D11) stands unconditionally: if RT2 misses on one core, the target relaxes, not the threading (user decision). Work packages WP-PERF, WP-RT, WP-ROB, WP-OFFLINE; none blocks gate M1. The offline and online split is ADR 0053. ADR 0052.

## Context

Until now the project optimized for accuracy (the DCD steady state within 1 %, D21) and for rigour (D16, D24, D29). The user states that the product is a simulator. Two properties become first-class requirements:

- **speed**: the plant model advances at least as fast as the wall clock;
- **robustness**: no failed step, no stall, a bounded cost per step, and graceful behaviour when an operator acts (pump trip, scram, valve, break).

Nothing in the plan so far bounds the cost of a slab. The known data points before this record:

- WP-L3 (PR #148, `docs/gates/L3.md` on its branch): the near-pure interface at α = 1e-6 takes 5 min for 13 slabs on 40 elements; a DG Newton failure costs 200 to 1600 Newton iterations before the all-FV retry; the first slab of discontinuous data does not converge at CFL ≈ 1, also for single-phase Euler.
- The R2 review of PR #148 (review 6384807451) reproduced the first-slab failure for Sod with `dg::march` at CFL 0.02 to 0.9 and traced it to the B term of the D17 scaling (rows of uniform data next to a jump sit at the round-off floor, a weight about 10⁶ times that of the jump rows, and the line search stalls), and, at CFL ≳ 0.25, to a Newton step from the rest predictor that overshoots by a factor 50 to 400.
- WP-SS (PR #145, `docs/steady.md`): the wrapper continuation does not reach the steady state in 20000 pseudo steps; T8 Algorithm 4.8 needs 40 and 47 pseudo steps (145 and 173 Newton iterations) on the test loop.
- The slow EOS surrogate test (`test_eos_surrogate_if97`, reported by the lead at about 350 s; not re-measured here).

### Measurements for this record

Sources and full output: `docs/decisions/evidence/0052_rt_bench.cpp`, `0052_rt_bench_network.cpp`, `0052_rt_bench_output.txt`. Integration tip `c9d6730`; the network cases on the head of PR #150 (`08818f1`), because the integration tip has no network residual. GCC 13.3, `-O3 -DNDEBUG`, built with `-j2`, one thread, Intel Xeon 2.1 GHz. The container is shared and had a load average of 9 to 20 on 4 CPUs during the runs, so absolute times are upper estimates; a repeated run agreed within 12 %. KINSOL defaults (D16), D17 scaling, exact J v, line or network preconditioner. No number below is estimated unless it says so.

**E1. Kernel times of one pipe** (`SystemSlab`, periodic, microseconds per element; block = unknowns per element = m (N+1)²).

| Law | N | Block | Residual | Exact J v | Line Jacobian assembly | Block-tridiagonal factorization | Solve |
|---|---|---|---|---|---|---|---|
| Euler, stiffened-gas water, K = 40 | 1 | 12 | 0.98 | 0.38 | 8.0 | 12.7 | 0.46 |
| | 2 | 27 | 2.1 | 0.94 | 70 | 120 | 1.8 |
| | 3 | 48 | 3.4 | 1.7 | 214 | 633 | 5.5 |
| | 4 | 75 | 6.1 | 3.0 | 634 | 1925 | 23 |
| BN, water / steam / N₂, K = 8 | 1 | 44 | 15 | 4.4 | 595 | 305 | 3.7 |
| | 2 | 99 | 29 | 10 | 2459 | 4480 | 30 |
| | 3 | 176 | 51 | 20 | 7921 | 27960 | 108 |

One assembly plus one factorization costs 250 residuals at N = 3 for Euler and 700 for BN. The factorization grows as the cube of the block, that is as (N+1)⁶.

**E2. Slab marches of one pipe**, smooth data, 20 slabs (10 for the longest step).

| Case | N | Δt | Wall per slab | Newton per slab | Krylov per Newton | Set-ups per slab |
|---|---|---|---|---|---|---|
| Water, 15.5 MPa, 5 m/s, h = 0.5 m, K = 40 | 1 | 100 ms (material CFL 1, acoustic CFL 364) | 3.9 ms | 1.15 | 1.00 | 1.00 |
| | 2 | 100 ms | 17 ms | 1.10 | 1.00 | 1.00 |
| | 3 | 100 ms | 57 ms | 1.10 | 1.00 | 1.00 |
| | 4 | 100 ms | 142 ms | 1.10 | 1.00 | 1.00 |
| | 3 | 0.27 ms (acoustic CFL 1) | 54 ms | 1.45 | 1.00 | 1.00 |
| | 3 | 200 ms | 55 ms | 1.30 | 1.00 | 1.00 |
| BN n = 3, relaxation, lock, Dalton forces, K = 8 | 1 | 3.6 ms (acoustic CFL 50) | 25 ms | 3.4 | 1.35 | 1.00 |
| | 2 | 3.6 ms | 119 ms | 3.2 | 1.31 | 1.00 |
| | 3 | 3.6 ms | 434 ms | 3.4 | 1.76 | 1.00 |

The wall time per slab does not depend on the time step: it is one set-up (assembly, factorization, the second assembly for the D17 scaling) whatever the step. Per element and slab: 0.10, 0.43, 1.4 and 3.6 ms for single-phase N = 1 to 4; 3.2, 15 and 54 ms for BN n = 3 at N = 1 to 3. Every slab pays one preconditioner set-up, because KINSOL forces a set-up at the start of each call (issue #108, still open in #139).

**E3. The APR1400 primary network** (`app/apr1400/primary.net` through `jct::EulerNetwork` and `jct::NetworkStepper` of PR #150): 18 pipes, 14 nodes, 121 elements (h from 0.76 to 3.74 m), stiffened-gas water, one degree for all pipes, no wall friction, no heat structures, pump placeholders. Start state: hydrostatic water at 5 m/s in every pipe, which is not a steady state of the network, so the march begins with a jump at every node and is a proxy for an operator action. Acoustic CFL 1 is Δt = 0.4 ms; material CFL 1 at 5 m/s is 152 ms.

| N | Unknowns | Residual | Jacobian assembly | Δt | Wall per slab (worst) | Newton per slab (max) | Krylov per Newton | Wall time / simulated time |
|---|---|---|---|---|---|---|---|---|
| 1 | 1528 | 0.42 ms | 1.2 ms | 50 ms | 33 ms (45) | 4.0 (4) | 1.8 | 0.65 |
| | | | | 100 ms | 40 ms (45) | 5.7 (6) | 1.5 | 0.40 |
| | | | | 200 ms | 60 ms (65) | 9.0 (10) | 1.9 | 0.30 |
| 2 | 3381 | 0.64 ms | 6.4 ms | 50 ms | 108 ms (156) | 4.5 (7) | 1.9 | 2.2 |
| | | | | 100 ms | 131 ms (186) | 6.2 (7) | 1.6 | 1.3 |
| | | | | 200 ms | 152 ms (208) | 8.2 (9) | 3.0 | 0.76 |
| 3 | 5960 | 1.1 ms | 24 ms | 50 ms | 437 ms (674) | 4.8 (8) | 2.2 | 8.7 |
| | | | | 100 ms | 475 ms (564) | 6.2 (7) | 1.9 | 4.8 |
| | | | | 200 ms | 565 ms (684) | 8.4 (11) | 3.2 | 2.8 |
| 4 | 9265 | 1.4 ms | 63 ms | 100 ms | 1.13 s (1.79) | 6.8 (10) | 2.8 | 11.3 |
| | | | | 200 ms | 1.57 s (1.91) | 8.8 (11) | 4.1 | 7.8 |

All slabs converged, also the first one after the jump at the nodes. At Δt = 200 ms the line search backtracked 17 to 32 times in 4 to 6 slabs. At N = 3 and Δt = 1 ms a slab takes 290 ms with 4 residual evaluations of 1.1 ms: the residual is 1.5 % of the slab. `NetworkStepper` assembles the Jacobian once for the D17 scaling, once for the preconditioner and once per Newton iterate for J v (5 assemblies of 24 ms in that slab); the factorization of 121 elements is about 77 ms by E1. Together these are more than two thirds of the slab, and the rest is proportional to them (equilibration, Schur complement, application of the assembled matrix).

**E4. Steady solve** (`tests/steady/test_steady_loop`, K = 10 and 20, N = 3): the whole test, with six continuation runs, calibration and the null transient, takes 27 s. Algorithm 4.8: 40 and 47 pseudo steps, 145 and 173 Newton iterations, 307 and 363 residuals.

**E5. What the measurements do not contain.** Heat structures, wall friction, the IF97 surrogates (the laws above are closed-form), the pump model, kinetics, the boiling secondary side, any real operator transient. The M1 model costs more than E3 by an amount that is not measured.

### What the measurements say

1. The cost of a slab is the cost of linearizing and factorizing, not of evaluating physics. Tuning kernels changes little; the number of assemblies and factorizations per simulated second decides.
2. On the code as it is, the single-phase primary network meets real time at a 100 ms slab for N = 1 only (0.40), is close for N = 2 (1.3) and is far for N = 3 and 4 (4.8 and 11).
   **At the 40 ms frame the user chose (§3) no degree meets the target.** No run was made at 40 ms; the wall time per slab barely depends on the step (E2), and the runs at 10 ms and 50 ms bracket it (`0052_rt_bench_output.txt`): 32 and 33 ms per slab for N = 1 (worst 37 and 45 ms), 116 and 108 ms for N = 2, 435 and 437 ms for N = 3, 1.03 and 1.01 s for N = 4. Against a mean budget of 20 ms and a worst case of 40 ms that is a factor 1.6 (N = 1), 5.5 (N = 2), 22 (N = 3) and 50 (N = 4) on the mean, and N = 1 also misses the worst case. A shorter frame does not make a slab cheaper, because each slab pays the same set-up.
3. With smooth data, Newton needs 1 to 2 iterations per slab at any step up to 200 ms; after a disturbance 4 to 11. A Krylov solve with a current exact factorization needs 1 to 4 iterations.
4. Projection, not a measurement: with the factorization kept across frames, a frame costs residuals, tangent products and triangular solves. For the 121-element network that is about 0.3 ms per Krylov iteration at N = 2 and 0.9 ms at N = 3 from E1, against 6.4 + 15 ms and 24 + 77 ms for one refresh. A frame of 4 Newton iterations with 2 Krylov iterations each would be about 2.5 ms (N = 1), 5 ms (N = 2) and 11 ms (N = 3) without a refresh; a full refresh adds about 3, 21 and 101 ms. This is the largest single lever and it is issue #108. At a 40 ms frame it is the only way any degree meets the target.
5. Two-phase elements are an order of magnitude more expensive per element (block 44 to 176 against 12 to 48), and the L3 failure cases are three orders of magnitude from real time.

No public source for the frame period of training simulators was read for this record. A search returned titles on RELAP5-based real-time simulators (a paper of the 2001 RELAP5 seminar, US patent 5619433); their host could not be reached from this session and nothing from them is used. The frame period of §3 is therefore not taken from a source: it is the user's decision.

## Decision

### 1. The requirement

1. stdg is the physics solver of a simulator. A change that makes the production profile slower or less robust needs the same justification as a change that makes a gate less accurate.
2. Accuracy is not traded silently. Every result says which profile produced it, and the production profile is measured against the verification profile (§2.4).

### 2. Two profiles of one code

A profile is a named set of inputs. There is one code path for the equations, the kernels, the Jacobians and the acceptance test.

| | Verification profile | Production profile |
|---|---|---|
| Purpose | gates (L, M), order and identity tests, the 1 % claim | the simulator |
| Time step | set by the case, Δt ∝ h in order tests | the fixed frame Δt_f; binary subdivision inside a frame only |
| Degree N | the degree of the gate (3, 4, per-pipe values of the net file) | one degree N_p for the network, an input of the profile, initial value 2 (§2.2) |
| Elements | the model's | the same elements |
| Solve level | default and `roundoff` (D29) | default, under a budget (§4) |
| Failure handling | D24 §3: PTC retry, opt-in subdivision, stop | the chain of §5 |
| Limiter | D25 | D25, with §7 |
| Statuses | D24 | D24 plus `degraded` (§5) |

1. The degree of a pipe in a `stdg-net` file is the verification default. A profile may set one degree for the whole network. This is what `test_jct_apr1400` already does.
2. N_p at the 40 ms frame, from the measured table and the projection of item 4 above:
   - without reuse of the factorization no N_p meets §3 (33 ms per slab at N = 1 against 20 ms);
   - with reuse, N_p = 1 and N_p = 2 fit the mean (projected 2.5 and 5 ms) and a full refresh inside one frame (3 and 21 ms);
   - N_p = 3 fits the mean (projected 11 ms) only if a refresh never falls into one frame: a full refresh is about 101 ms, 2.5 frames. It needs the refresh spread over frames pipe by pipe or the smaller blocks of WP-PERF item 4;
   - N_p = 4 is out of reach on one core without item 4.

   N_p = 2 stays the initial value, conditional on WP-PERF items 2 and 3; N_p = 1 is the fallback. These are projections on the benchmark host for a model without heat structures, friction or IF97. WP-PERF reports the frame cost for N_p = 1, 2, 3 on the reference core of §3 after its items 2 and 3, and the value is then fixed by the rule: the largest N_p that meets §3 there.
3. The element count is not lowered for speed. It is set by the geometry (element boundaries at area jumps, junctions, structure ends, D51) and by `h_max`. A coarser production mesh is a different model with its own offline package (ADR 0053) and is not excluded, but is not the default.
4. **Accuracy of the production profile.** The offline tool solves the steady state on the production discretization itself (ADR 0053 §2) and reports, for every class P quantity of D21, the difference to the verification-profile value. The 1 % claim of D21 is a claim of the verification profile. The production profile states its own figures, and a production value outside the D21 tolerance is reported as such, not hidden.
5. Acoustics are not resolved in the production profile (acoustic CFL of the order of 10² at 40 ms on the primary network). The implicit slab damps them. Water hammer and other pressure-wave cases are verification-profile cases.

### 3. Targets

Four of these are **user decisions** of 2026-12-17 and are marked (U). The rest is engineering judgement that the user may override.

| Quantity | Target |
|---|---|
| Hardware (U) | one core of a typical consumer PC or laptop ("Typical PC and laptop"), not of a workstation or server |
| Frame period Δt_f (U) | 40 ms ("25 Hz"); an input of the profile |
| Mean wall time per frame | ≤ 0.5 Δt_f = 20 ms over each scenario of the milestone |
| Worst wall time of any frame | ≤ Δt_f = 40 ms |
| Frames that end `degraded` | counted and reported per scenario; 0 in the RT1 scenarios |
| Frames without a returned state | 0, always |
| RT3: breaks and two-phase flow in the primary (U) | always returns; speed reported, not a target ("Always returns, speed reported") |
| RT2 missed on one core after WP-PERF (U) | the target relaxes ("Relax the target"); serial stays (§9) |

The factor 0.5 leaves the other half of the frame to whatever else the simulator runs and gives a 2× fast-time mode.

**Hardware and the benchmark host.** Every time in this record was measured on a shared 2.1 GHz Xeon core under a load average of 9 to 20. A current laptop core is expected to be faster than that, so the figures are a conservative proxy, but this is an expectation and not a measurement. WP-PERF declares a reference laptop-class machine (model, core, compiler, flags) and reports every figure of its harness on one core of it; the targets are judged there and nowhere else.

**Are 0.5 and 1 frame consistent with the evidence at 40 ms?** The mean target is consistent with the projection with a held factorization (2.5, 5, 11 ms for N_p = 1, 2, 3) and inconsistent with the code as it is (33 ms at N = 1). The worst-case target is kept, with one inconsistency stated: the counted worst case of the chain of §5 with the initial budgets of §4.5 does not fit 40 ms at N_p = 2. Level 0 alone, run to its full budget of 8 Newton iterations with 10 Krylov iterations each, is about 31 ms by the unit costs of E1, and a refresh adds 21 ms. At N_p = 1 the same is about 11 ms and 3 ms. The target does not give way here; the budgets do: WP-RT sets them from the unit costs on the reference core so that the counted worst case of the whole chain is at most one frame, and N_p falls to 1 if no such budget leaves the chain useful.

Milestones:

| Milestone | Model | Scenarios | Status of the target |
|---|---|---|---|
| RT1 | the M1 model, production profile | null transient from a loaded snapshot; trip of one and of four pumps with coastdown; reactor trip; a valve stroke; a 10 % step in secondary heat removal | required |
| RT2 | the M2 model (boiling secondary side, two-phase pressurizer) | the RT1 set; loss of feedwater; a pressurizer in-surge and out-surge | required; if missed on one core after WP-PERF, the target relaxes (user decision, §9) |
| RT3 | breaks (D18) and two-phase flow in the primary | small break through a critical-flow junction; double-ended break through open ends | always returns (§5, §6); speed reported (user decision) |

### 4. A budget is a resource limit

1. D16 stands without change. `fnormtol` and `scsteptol` keep KINSOL's defaults in both profiles, and the D17 scaling decides what converged means. D24 §1 stands: `converged` means KINSOL's residual test at the returned iterate.
2. A **budget** limits work: Newton iterations per attempt, Krylov iterations per Newton iteration, preconditioner refreshes per frame, subdivision depth, certificate boxes (D25). It is a path parameter in the sense of D24 §2: it cannot change which iterates are accepted as `converged`. It is listed in `docs/solver.md` with its value, a result says when a budget ended an attempt, and no test asserts a tuned value.
3. Budgets are **counted, not timed**. The wall clock never steers the solver. Two runs of the same scenario on the same build give the same states, whatever the load of the machine. The wall-clock bound of §3 follows from the counted budget times the unit costs measured on the target hardware (WP-PERF), and the driver reports the measured wall time and the overruns of every frame.
4. What a budget may do that a tolerance may not: end an attempt early. What it may not do: turn the iterate at which it ended into a converged one. The iterate goes to the next level of §5 or is accepted only under the name `degraded`.
5. Initial values of the production profile, from E2 and E3 at slabs of 10 to 100 ms (1 to 2 Newton iterations with smooth data, up to 10 after the jump at the nodes; 1 to 4 Krylov iterations), to be replaced by WP-RT with its own measurements and under the worst-case rule of §3: 8 Newton iterations per attempt, 10 Krylov iterations per Newton iteration, one refresh per frame at level 1, subdivision depth 2. KINSOL's 200 iterations stay the limit of the verification profile.

### 5. Every frame returns a state: the chain

The frame driver advances the model by exactly Δt_f per call and returns a state and a status. The state is always admissible (D19). The chain is fixed, each level has a counted budget, and the level that produced the state is reported.

| Level | Action | Result if it meets KINSOL's test | Otherwise |
|---|---|---|---|
| 0 | Newton from the frame predictor with the preconditioner held from earlier frames | `converged` | level 1 |
| 1 | refresh the linearization and the factorization at the current iterate, continue | `converged`, refresh counted | level 2 |
| 2 | the same frame with every flagged element, or all elements, on the low-order subcell rows of D6 and D25 | `converged`, low-order frame counted | level 3 |
| 3 | binary subdivision of the frame, depth ≤ budget, each sub-slab through levels 0 to 2 | `converged`, subdivided frame counted | level 4 |
| 4 | terminal step (below) | never `converged` | status `degraded` |

**Terminal step.** One linearized step of the low-order rows from the last accepted state: one assembly, one factorization, one solve, and a step length θ ∈ (0, 1], the largest of 1, ½, ¼, … for which the new state is admissible. If no θ down to the smallest representable halving gives an admissible state, the state is held (θ = 0). The cost is bounded by construction. The result is accepted with status `degraded`, with its scaled residual ‖f_scale F‖∞ and its conservation defect reported. It is never reported as converged, is never gate evidence, and a scenario of RT1 with one degraded frame fails RT1. WP-ROB proves, in a short theory note before the step is implemented, that the scaled update of the flux-form low-order rows conserves the invariants that the rows conserve, and states what it loses (time accuracy, and for θ < 1 the consistency of that frame).

**Rules.**

1. No level calls the pseudo-transient retry of D24 §3, the `roundoff` level of D29 or any steady solve. They have no bounded cost (E4, PR #145).
2. The frame path allocates no memory and does no file access after start-up.
3. Simulated time always advances by Δt_f. If frames overrun the wall clock, the driver reports that the simulator is slower than real time; it does not skip physics to catch up.
4. `degraded` frames in sequence are counted. The driver raises a `diverging` alarm to its caller at a declared count (a listed parameter, initial value 10) and keeps returning states. Stopping the scenario is the caller's decision.
5. The chain is the production profile's recovery. `march()` and the gates keep D24 §3.

### 6. Operator actions

1. Inputs change at frame boundaries. Inside a slab every boundary datum is a Chebyshev series in τ (D15), so an action is a ramp over at least one frame. A stroke or opening time shorter than a frame is lengthened to one frame, and the driver reports it. The opening time of a break is a declared input of the case with the default of one frame.
2. Pump trip and coastdown, reactor trip and valve strokes are smooth forcing in this sense and belong to RT1.
3. A break creates data with a jump. The first-slab failure of PR #148 is exactly this case, and it also occurs in single-phase Euler. Its cause is a D17 matter (the B term) and a predictor matter, and both are being ruled on issue #91 by the decision authority for L3. This record does not amend D17. It sets the requirements that ruling and its implementation must meet in the production profile:
   - the first frame after a jump in the data converges at the frame step, or leaves through the chain of §5 within its budget;
   - no start-up ramp of the time step that the caller did not declare (the review of #148, B3);
   - the cost of that frame is within §3.
4. The same holds for the D17 quantity T = |J| U, which today needs one extra Jacobian assembly per slab (E3). The production profile needs T from the linearization that the preconditioner holds. Whether D17 allows a T that is one or more frames old is put to the same ruling on #91; until it is answered WP-PERF measures both.

5. **Answered** (ADRs 0054 and 0055, merged after this record). The residual scale gets one factor per field (ADR 0054), which removes the stall of the first slab; a strong jump then ends the DG attempt early and the low-order rows take the slab, and a frame that exceeds its budget leaves through the chain (ADR 0055 §8). No ramp is a library default. In the production profile T may be the one stored with the held linearization, with its age reported per frame; WP-PERF measures the effect and the permission is confirmed or withdrawn with that number (ADR 0054 §5). Items 3 and 4 above are kept as the questions that were asked.

### 7. Interaction with earlier decisions

| Decision | Effect |
|---|---|
| D2 | Unchanged. The implicit slab is what allows a 40 ms frame at an acoustic CFL of about one hundred (E2, E3). |
| D11 serial | Stands, unconditionally (user decision). See §9. |
| D15 | Unchanged. |
| D16 | Unchanged; §4 states why a budget is not a tolerance. |
| D17 | Not amended here. Two requirements were passed to the ruling on #91 (§6.3, §6.4) and are answered by ADRs 0054 and 0055 (§6.5). |
| D19 | Unchanged, and now also a property of every returned state: the driver never returns an inadmissible state, and the terminal step is cut to the admissible set. `extended` states are counted per frame as before. |
| D24 | §1, §2, §5, §6 unchanged. §3 (recovery in `march()`) is the verification profile; the production profile uses the chain of §5, in which subdivision is a level and the PTC retry is absent. One status is added for the frame driver only: `degraded`, for which `converged()` is false. D24's cap of 5 subdivision levels stays the upper limit of the budget. |
| D25 | Unchanged as a rule (only exact conditions flag). In the production profile the a-posteriori loop is bounded: one re-solve per level, sticky flags as now, and an undecided certificate goes to the low-order rows as D25 already says. The cost of a failed DG attempt is bounded by the Newton budget instead of KINSOL's 200 iterations. |
| D26, D45, D46, D47, D49 | Unchanged, and offline only (ADR 0053). The 40 to 47 pseudo steps of Algorithm 4.8 are not a real-time cost. |
| D29 | The `roundoff` level is a verification and offline level. The production profile runs the default level. The algebraic error of the default level (about 10⁻⁷ at N = 4, ADR 0029) is far below anything a simulator shows. |
| D41 | A design brief also states the cost of what it adds to the frame path (evaluations per call, whether a loop inside has a fixed bound). |
| D42 | The performance job of §8 reports and never gates. |
| Issues #108, #139 | Reuse of the linearization and the factorization across slabs is mandatory for the production profile at a 40 ms frame (no degree meets the target without it) and is the first solver item of WP-PERF, not a P2 follow-up. |
| EOS choice (D4, D34) | The cost per evaluation and the existence of a fixed bound on inner iterations are criteria of the (A)/(B) decision. Candidate (B) solves for T by an inner Newton iteration; an inner iteration in the frame path needs a counted bound and a defined result when the bound is reached. |

### 8. Work packages

| WP | Content | Starts | Needed for |
|---|---|---|---|
| WP-PERF | (1) benchmark harness `benchmarks/rt` from the evidence sources of this record: unit costs per element (residual, J v, assembly, factorization, solve), frame cost on `primary.net`, a forced worst-case frame; every figure reported on one core of a declared reference laptop-class machine (§3); a CI job that publishes the table as an artifact and a job summary and never fails on a number; (2) one linearization per Newton iterate shared by scaling, preconditioner and J v, with J v from the tangent kernel; (3) **mandatory**: reuse of the factorization across slabs with a counted refresh policy (#108), including a refresh spread over frames pipe by pipe; (4) block factorization cost: the τ-decoupled preconditioners of T7 (`TauMeanLinearization` exists), which replace a block of m (N+1)² by blocks of m (N+1); (5) allocation-free frame path; (6) data layout and vectorization of the element kernels, last, since the residual is under 2 % | now | RT1 |
| WP-OFFLINE | model package and IC snapshot of ADR 0053: the offline tool, the loader, the validation at load | when the M1 driver (PR #153) can write a certified state | RT1 |
| WP-ROB | (1) the first frame after discontinuous data: implementation of the ruling on #91, with the requirements of §6.3; (2) theory note and implementation of the terminal step; (3) failure-cost bounds: the Newton budget on DG attempts, the bounded a-posteriori loop; (4) an operator-action test set on a small network (trip, stroke, break opening) that reports the level of §5 reached per frame; (5) a guard on every callback so that no exception leaves a frame (the unguarded scaling hook noted in the review of #148) | item 1 now, with #91; the rest with WP-RT | item 1: L3 gate and RT1; rest: RT1 |
| WP-RT | the frame driver: profile, budgets, the chain of §5, statuses and counters, input sampling at frame boundaries, wall-time report, the RT1 scenario set | after WP-PERF items 1 to 3 and WP-OFFLINE | RT1, RT2 |

Order relative to the gates:

```
M1 (steady, offline) ── WP-OFFLINE ──┐
WP-PERF 1-3 ─────────────────────────┼─ WP-RT ── RT1 ──┐
#91 ruling ── WP-ROB 1 ── WP-ROB 2-5 ┘                 ├─ RT2 ── RT3 (reported)
M2 ────────────────────────────────────────────────────┘
```

**Gate M1 is not stalled.** M1 is a steady state and a null transient from a certified state: smooth data, solved offline. No item of this record is a precondition of M1. The first-slab failure does not occur in M1. It is a precondition of the L3 gate (PR #148 needed a ramp to run its Riemann cases) and of RT1.

### 9. Serial (D11)

D11 stands, without a condition. This is a user decision: if the M2 model misses §3 on one core after WP-PERF, **the target relaxes, not the threading**. Nothing is built for threads, and no later milestone reopens the question by itself.

What relaxing means is fixed here so that it is not improvised at RT2. The order is: first N_p is lowered to 1; then the mean and worst-case factors are raised and the achieved figures are stated in the RT2 report; the frame period of 25 Hz is the user's and is changed only by the user. A relaxed RT2 is reported as relaxed, with the measured mean and worst frame time on the reference core.

The evidence that this is not hopeless for RT1: with a held factorization the projected frame cost of the single-phase network is 2.5 to 11 ms against 20 ms. The evidence that RT2 is at risk: the M2 model adds two-phase elements whose set-up costs 0.9 ms (N = 1) to 36 ms (N = 3) per element (E1), heat structures and the IF97 surrogates, none of which is in E3.

## Alternatives considered

- **A wall-clock deadline that cuts the solve.** Rejected: the result of a run would depend on the load of the machine, a scenario could not be replayed, and a test could not assert anything about it. The counted budget gives the same bound once the unit costs are known.
- **A looser `fnormtol` in the production profile.** Rejected: it is a hand-picked tolerance (D16), it changes what `converged` means between profiles, and E2 shows that the tolerance is not what costs time (1 to 2 Newton iterations per smooth slab).
- **Explicit or semi-implicit time stepping for speed.** Rejected: the acoustic CFL limit is 0.4 ms on this network, 100 steps per 40 ms frame; D2 stands.
- **Returning the last Newton iterate when the budget ends.** Rejected as the terminal rule: an iterate of a failed nonlinear solve has no conservation property and may be inadmissible. The terminal step has a bounded cost and a stated property.
- **Stopping the simulator on a failed frame, or holding the state until a retry succeeds.** Rejected: both are the stall the user rules out. Holding survives only as the θ = 0 end of the terminal step.
- **Pseudo-transient retry inside a frame.** Rejected: up to 200 pseudo steps by default and no bound on its success (PR #145).
- **One profile.** Rejected: N = 4 costs about 1 s per slab today (E3), 25 frames, before the `roundoff` level is added, and N = 2 with a budget cannot carry an order gate.
- **Fewer elements instead of a lower degree.** Not the default: element boundaries are fixed by the geometry and by D51, and the block cost falls as (N+1)⁶ with the degree but only linearly with the element count.
- **Parallelism.** Rejected by the user's decision (§9). The measured gap is in any case closed more cheaply by not repeating assemblies and factorizations, and threads would hide that.
- **A CI gate on performance.** Rejected: hosted runners are shared and their timing varies; a failing number would block merges for reasons unrelated to the change (D42). The job reports.

## Consequences

- `docs/solver.md` gets the table of budgets of the production profile next to the path parameters of D24 §2 (WP-RT).
- Results, evidence files and gate reports name the profile.
- PR #150 (WP-JCT): `NetworkStepper` is the measured baseline. Its five assemblies per slab, the allocations in its scaling hook and the forced set-up per solve are WP-PERF items and do not block the merge.
- PR #148 (WP-L3) and issue #91: the start-up ramp cannot be a hidden default; the first-slab ruling on #91 carries the requirements of §6.3; the L3 gate report adds wall time per slab and the cost of each failed solve, reported.
- Issue #89 (WP-S1): M1 is unchanged and stays in the verification profile. The M1 driver additionally reports the steady state on the production discretization (§2.4) once WP-OFFLINE exists; this is not part of the M1 gate.
- Issue #92 (WP-CLOS): a closure in the frame path is an explicit function with a fixed operation count or a loop with a counted bound and a defined result at the bound; its cost per call is reported in the PR.
- The (A)/(B) EOS decision reports the cost per evaluation in the slab and the iteration bound.
- New issues: WP-PERF, WP-OFFLINE, WP-ROB, WP-RT.
- Decided by the user and recorded in §3 and §9: the hardware, the frame rate, the RT3 target, and what yields if RT2 misses.
- Still open for the user, and not needed before WP-RT starts: whether a `degraded` frame is acceptable in a training scenario or must stop it (§5 keeps returning states and raises an alarm until this is answered); the operating points of the IC library and whether packages and snapshots must be portable between builds (ADR 0053).
