# 0059. The operation count in κ⋆: the count of the D17 floor of the same row

Status: Accepted

Source: issue #91 (decision request 5 of PR #148), ADR 0027 §9 and §10

Summary: **κ⋆ = u^(1/3) / (100 γ_n) uses the n that the D17 floor of that row uses: `operation_count()` of the slab component, the law's pointwise count plus the element pipeline.** It is computed from the shared helper of `solver/scaling.hpp`, not from a second formula. ADR 0059.

## Context

- ADR 0027 §9 derives κ⋆ from the D17 floor: a lock row is accepted at |F| ≤ 100 γ_n κ X, so its non-lock terms are resolved to u^(1/3) at κ⋆ = u^(1/3)/(100 γ_n). It quotes 1.6e6 for the pointwise count 344 of n = 3 and adds "the element pipeline adds to it". §10: the count of a law is the pointwise count plus the pipeline.
- PR #148 uses `SystemSlab::slab_operation_count` (N = 2, n = 3: 379, κ⋆ = 1.44e6), which is what `SlabSystem` passes to `d17_scales`. `slab_report.hpp` has its own `gamma_n`. The review confirms the values agree (verified item 5).

## Decision

1. n is the declared count of the residual row: `operation_count()` of the component that owns the row. The γ_n in κ⋆ is the γ_n of the floor, by the derivation; no other count is meaningful.
2. κ⋆ is evaluated as the reciprocal of `solver::d17_floor(1, n)`, so that the two cannot drift. The duplicate `gamma_n` is removed.
3. The subcell rows use the same declared count as the DG rows of the component, as the floor does.
4. ADR 0054 does not change κ⋆: the floor factor 100 γ_n/u^(1/3) is the same.

## Alternatives considered

- **The pointwise count of the law.** It gives the 1.6e6 quoted in ADR 0027, which that record already marks as a lower count than the one in use.

## Consequences

- **PR #148:** `slab_report.hpp` as in Decision 2. `docs/bn.md` cites this record.
