# 0055. First slab of discontinuous data: no ramp in the library, the existing recovery order, and the canonical predictor stays

Status: Accepted

Source: issue #91 (decision request 2 of PR #148), review 6384807451 item B3, ADR 0052 §6.3

Summary: **The start-up failure was the scaling of D17 (ADR 0054), not the discretization and not the predictor; with it fixed, a strong jump ends the DG attempt after two Newton iterations and the low-order rows take the slab.** A ramp of the time step is a time grid chosen by the case: it is not a path parameter, not a tolerance and never a library default. None of the three proposals (ramp, all-FV first, another predictor) is adopted. The overshoot of the Newton step from the rest predictor is an inadmissible iterate (D19) and is handled by the recovery that exists: flags from the last finite iterate, all elements if none, then the next level of the profile. ADR 0055.

## Context

- PR #148, decision request 2: a ramp Δt/8 → Δt "as a listed path parameter", or the all-FV solve as the first attempt after jump data, or a better predictor. Finding 3: a failed DG solve costs 200 to 1600 Newton iterations before the all-FV retry.
- Review 6384807451 B3: main cause the B term of D17; second cause at CFL ≳ 0.25, the exact Newton step from the rest predictor overshoots (max |u| 51 for DG and 375 for all-FV at CFL 0.9, against 0.93), and the solve ends with `KIN_REPTD_SYSFUNC_ERR`.
- ADR 0052 §6.3: the first frame after a jump converges at the frame step or leaves through the chain within its budget (8 Newton iterations per attempt, 10 Krylov iterations per Newton iteration, one refresh, subdivision depth 2); no ramp the caller did not declare.
- D24 §2: a path parameter cannot change which iterates are accepted. D24 §3: the slab length is part of the discretization.
- L1-D note §6 (merged with PR #75): after a failed solve the flags are those of the detection on the last finite iterate, widened, and all elements if the detection finds none.
- Measured for ADR 0054 (its table, columns (A) and (C)): Sod, K = 20, N = 2, CFL 0.9. DG rows: failure after 2 Newton iterations with 9 inadmissible residuals. All-FV rows: converged in 8 to 11 Newton iterations (Roe; 46 to 63 Krylov iterations in all) and 4 to 7 (Rusanov). At CFL 0.1125 both encodings converge in 4 to 5. A jump of a factor 2 converges with DG rows at CFL 0.9 in 4 to 5.

## Decision

1. **Cause.** Finding 3 is recorded as: the scaling defect of ADR 0054 for every CFL, and for strong jumps at CFL of order one a Newton step that leaves the admissible set. Neither is a defect of the predictor.
2. **Ramp.** A sequence of slab lengths is part of the discrete problem. It is data of the case, declared by the caller, written to the result, and named in a gate report as "time grid of the case". It is not a path parameter in the sense of D24 §2 and not listed in `docs/solver.md`. No library function shortens the first slab on its own. `halve_dt` (D24 §3) stays the only subdivision the library performs, opt-in in the verification profile and a level of the chain in the production profile (ADR 0052 §5).
3. **The gates of PR #148 are run again without a ramp** after ADR 0054 is implemented. A case that still needs one keeps it as declared case data, with the Newton failure it avoids stated next to it.
4. **All-FV as the first attempt: not adopted.** It needs a rule that says the data have a jump, which would be a detector outside D25 §1. The loop already reaches the low-order rows, and the failed attempt is now short.
5. **Predictor: unchanged.** The canonical predictor (slab-start state constant in time, with the slab's boundary data) defines B (D17) and stays. A predictor that reads FV-encoded start data changes nothing for uniform rows and is not adopted.
6. **Overshoot.** No step limit is added. An iterate outside the admissible set is a recoverable failure of the residual (D19); KINSOL's own halving of the step applies (up to 5 times at the full step). A solve that ends on it is a failed solve, and the order of L1-D note §6 is confirmed for systems: detection on the last finite iterate flags the elements with an inadmissible state; if it flags none, all elements; then, in the verification profile, the PTC retry and the opt-in subdivision (D24 §3), and in the production profile the next level of the chain.
7. **A slab solved on low-order rows after a failed solve is a different discrete problem for that slab.** It is counted (`failed_solves`, FV element-slabs) and reported, and order or identity evidence is valid only without it (ADR 0061).
8. **Answer to ADR 0052 §6.3.** With ADR 0054 the first slab converges or fails early instead of stalling. It is not promised to converge inside 8 Newton iterations: the measured all-FV solve of Sod at CFL 0.9 took 4 to 11. A frame that exceeds the budget leaves through the chain, which is what §6.3 asks. The measurements here are at acoustic CFL ≤ 1; WP-ROB item 1 repeats them at the frame step (acoustic CFL 10² to 10³) on a break opening and reports the level reached.

## Alternatives considered

- **Ramp as a library default or path parameter.** Rejected, Decision 2, and ADR 0052 §6.3.
- **A cap on the Newton step relative to the state.** A chosen number; KINSOL's halving and the fallback already bound the damage.
- **Start the first slab from a linearized Riemann solution.** A second predictor with its own B; no evidence that it is needed once the scaling is right.

## Consequences

- **PR #148:** `docs/gates/L3.md` and the description call the ramp a time grid of the case until it is removed; the lines "D16 / D24 held" and finding 3 are corrected; decision request 2 is closed by this record and ADR 0054.
- **WP-ROB item 1** (ADR 0052): the scaling pull request of ADR 0054, then the first-frame measurements of Decision 8.
- The non-blocking review item on the unguarded scaling hook (an inadmissible predictor throws out of `KinsolSolver::solve`) is part of WP-ROB item 5; an inadmissible predictor is a failed solve, not an exception.
