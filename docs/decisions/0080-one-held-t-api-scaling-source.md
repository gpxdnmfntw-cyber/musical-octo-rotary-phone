# 0080. Held T: the one interface is `scaling_source`, with the age of T reported

Status: Accepted

Source: PR #171 (`ProblemOptions::terms`, open item 3), review 6385898206 on PR #171 (item B1), PR #162 (`ProblemOptions::scaling_source`), PR #164, ADR 0054 §5, ADR 0077 §1.5 and §2

Summary: **`SlabSystem::ProblemOptions::scaling_source` with `ScalingSource::{recompute, held}` of PR #162 is the only switch for the source of T; `TermSource`, `ProblemOptions::terms`, `refresh_terms()` and `terms_age()` of PR #171 are removed before #171 merges.** ADR 0077 §2.3 allows a held T only together with the preconditioner it was computed with, recomputed at every refresh and invalidation. PR #162 holds T with that linearization and resets it with `invalidate_linearization()`; the hook of PR #171 is refreshed by hand, is tied to nothing and has no user. What PR #171 has and PR #162 lacks is the age that ADR 0054 §5 requires: PR #162 adds it as `scaling_age`. The default stays `recompute`, in the library and in the production profile, until the count of ADR 0054 §5 and ADR 0077 §2.4. ADR 0080.

## Context

- PR #171: `ProblemOptions::terms = TermSource::held` reuses the T of the last `refresh_terms()`; `terms_age()` counts scaling calls since then. Default `current`. One test checks the age. Nothing else uses it.
- PR #162: `ProblemOptions::scaling_source = held` gives T = |J_s| U(u⁰), J_s the unfactorized Jacobian of the last set-up; `MarchOptions::scaling_source` passes it on; `invalidate_linearization()` drops it; `LinearizationStats` counts `scaling_recomputed` and `scaling_held`. PR #164 passes the same option through `StepperOptions::scaling_source`. Neither reports an age.
- Review 6385898206 of PR #171, item B1 (blocking): the held T of #171 is not tied to the preconditioner's linearization; it lives on the `SlabSystem` and a `current` solve replaces it silently; `d17_terms` still assembles J on every call, so `held` saves no work; ADR 0054's Consequences do not list a held T in the scope of that pull request. The review recommends removing it from #171 and keeping `scaling_source` of #162. It approves the rest of #171.
- ADR 0054 §5: B and U are always current; every refresh recomputes T; a frame reports the age of its T in frames. ADR 0077 §2: not a path parameter; held only with its preconditioner; default by one count that WP-PERF owes.

## Decision

1. **Surviving interface:** `dg::SlabSystem::ScalingSource { recompute, held }` and `ProblemOptions::scaling_source`, passed on by `MarchOptions::scaling_source` and `jct::StepperOptions::scaling_source`. No second switch and no manual refresh: T is recomputed when the preconditioner is set up again and after `invalidate_linearization()` (ADR 0077 §1.5).
2. **PR #171 adapts by removal:** `TermSource`, `ProblemOptions::terms`, `refresh_terms()`, `terms_age()`, the held branch of `d17_scaling`, the test `held_terms_age_is_reported` and the two sentences in `docs/solver.md`. Its open item 3 is closed by this record. #171 then contains the scale of ADR 0054 §1 only.
3. **PR #162 adapts by addition**, when it merges the integration branch after #171:
   - the held T enters the formula of ADR 0054 §1: T_f is the maximum of the held T, B_f and U are current, a row with T_i = 0 keeps the scale 1;
   - `LinearizationStats::scaling_age`: the number of scaling calls since T was last recomputed, 0 with `recompute` and after every refresh and invalidation; the march and the network stepper pass it on, and a frame reports it (ADR 0054 §5);
   - a test of the age, in place of the one removed from #171.
   PR #164 follows #162 and needs no change of its own for this record.
4. **T = |J_s| U(u⁰) with the current U** is the held T of ADR 0054 §5. It needs no assembly, B and U are current as §5 requires, and it is what PR #162 measured.
5. **Defaults are unchanged:** `recompute` in the library, the verification profile, gates, the certificate, the `roundoff` level and offline solves (ADR 0079 included); in the production profile `recompute` until the count of ADR 0077 §2.4 is zero in both scenarios.

## Alternatives considered

- **Keep `TermSource` and drop `scaling_source`.** Rejected: its refresh is a call by the user, which ADR 0077 §2.3 does not allow, and PR #162 and PR #164 already carry the other name through the march, the stepper and the harness.
- **Keep both, one as an alias.** Rejected: two switches for one quantity that changes the acceptance test.
- **Let the later of the two pull requests adapt.** Rejected: the order of merging would then pick the interface.

## Consequences

- PR #171 loses about one test and one option; its evidence tables do not use `held` and stay valid.
- `docs/solver.md` describes the source of T under the D17 scaling (ADR 0077), once, from PR #162.
