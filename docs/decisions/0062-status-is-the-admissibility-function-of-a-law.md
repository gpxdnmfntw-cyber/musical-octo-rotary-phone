# 0062. System laws: `status` is the one admissibility function of the concept (amends D27 §7)

Status: Accepted

Source: review 6384807451 (non-blocking item 1) on PR #148, PR #150, ADR 0027 §7, ADR 0019 §1 and §2

Summary: **The `SystemLaw` concept requires `status(q, a)` and nothing else for admissibility; it returns `invalid` exactly when a hard condition of ADR 0019 §1 fails.** `admissible(q, a)` is no longer part of the concept; a law may keep it only as `status != invalid`. The slab calls `status`. PR #150 switches when it meets PR #148. ADR 0062.

## Context

- ADR 0027 §7: the concept gets `status(q, a)`; "`admissible(q, a)` stays and is the hard test of ADR 0019 §1; it is false exactly when `status` is `invalid` or an exact condition fails".
- PR #148 removes `admissible` from the concept; the laws keep it. The review checked that for `EulerLaw` and `bn::law` the old `admissible` equals `status != invalid`, and that no other law exists besides the two toy laws.
- PR #150 (open) calls `law_.admissible(...)` inside `SystemSlab` and edits the same comment block.

## Decision

1. `status(q, a)` returns the shared type of ADR 0019 §2 and is `invalid` if and only if a hard condition of ADR 0019 §1 fails: A ≤ 0, a volume fraction or partial mass ≤ 0, a value not finite, the EOS status `invalid`, c² ≤ 0. The non-EOS conditions are part of it.
2. `admissible` is not in the concept. Two functions that must agree are one too many; with Decision 1 the second carries no information. A law may provide `admissible(q, a)` defined as `status(q, a) != eos_status::invalid`, and no other definition.
3. `SystemSlab`, the loops and the network code call `status`. Whichever of PR #148 and PR #150 is merged second adapts.
4. ADR 0027 §7 is amended by this record in that one sentence; the rest of §7 (face `valid` flag, no `face_status`, counts per slab and phase) stands. Citations of "D27 ruling 8" in PR #148 mean ADR 0027 §7.
5. A law test asserts Decision 1 for each hard condition (one state per condition).

## Alternatives considered

- **Keep both in the concept** (ADR 0027 §7 as written). Rejected, Decision 2.

## Consequences

- **PR #148:** the documents say "the concept requires `status`; `admissible` is a derived convenience (ADR 0062)"; the test of Decision 5 for `EulerLaw` and `bn::law`.
- **PR #150:** `status()` in place of `admissible()` after the merge of #148.
