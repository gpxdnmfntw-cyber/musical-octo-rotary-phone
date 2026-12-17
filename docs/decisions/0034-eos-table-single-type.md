# 0034. EOS surrogate tables: one owning type, one status enum, runtimes ported to format v1

Status: Accepted

Source: PLAN.md D34, PR #72

Decision authority ruling under D20 on the shared view type raised in the review of PR #72 (L2-A, issue #56).

## Context

Two in-memory representations of an EOS surrogate table exist.

- `stdg::eos::surrogate_a::{table_view, patch_view, error_header}`, merged with L2-B (the runtime of candidate (A)). PR #83 (L2-C, candidate (B)) has its own `surrogate_b` table header.
- `stdg::eos::table::{table, phase, patch, series2}` of PR #72: the reader of table format v1 with validation, the reference evaluator `table::evaluate()` (3-jet, status), and stored check vectors.

The reviewer of PR #72 recommends the second as the single owning type, a non-owning span view for hot loops, and a port of the merged runtime to the format v1 rules with one status enum.

### Evidence

**E1. The two evaluate different functions** (review of PR #72, §8). The merged runtime uses lateral `ramp[4]` weights, a fallback when all weights vanish, and a clamped-cubic continuation computed at run time. Format v1 uses the ζ-chain blend of T3 D9.4, stored extension pieces (T3 D10.1), and `lin_rho` with κ = n₁, for both candidates. A mapping of fields cannot reconcile them.

**E2. Format v1 is the one that was verified.** The review reproduced every T3 §7 row on fresh states against an independent reference, regenerated the tables byte for byte, and after the fixes the reader certifies the piece identity, w > 0 and the width gate with derived bounds.

**E3. Three status enums are in sight.** `stdg::euler::eos_status` {in_table, extended, invalid} is on the base; the table reader and the runtimes each carry their own. D19 defines the meaning once.

**E4. Other modules already consume the runtime of (A).** PR #118 (bulk state of the wall closure) and PR #119 (`water_viscosity_of_state`) use `surrogate_a::entropy_eos`.

## Decision

1. `stdg::eos::table::{table, phase, patch, series2}` is the single owning in-memory type of a surrogate table, for both candidates.
2. A non-owning view is derived from it for hot loops: spans into the storage of a `table`, trivially copyable, with no data of its own. It lives in `stdg::eos::table`.
3. `stdg::eos::surrogate_a::{table_view, patch_view, error_header}` are retired, and the corresponding types of `surrogate_b` with them. The error figures come from `patch::errors`.
4. Both runtimes implement format v1: the ζ-chain blend, the stored extension pieces, `lin_rho`. The lateral ramp weights, the vanishing-weight fallback and the run-time continuation are removed.
5. One status enum: `stdg::euler::eos_status`, aliased in `stdg::eos::table`. Its meaning is that of D19.
6. `table::evaluate()` with the stored check vectors is the conformance oracle of every runtime. A runtime reproduces the status of the oracle exactly; the deviation of the jets is reported per component, with the rounding bound where one is derived, and is not a gate with a chosen threshold (D16).
7. Indicators that do not change the status stay separate from it: `stability()` of PR #72, and `in_transition_band` of ADR 0035.
8. The decision between candidates (A) and (B) (PLAN.md §4) is taken only on runtimes that pass item 6, so that both evaluate the tables that L2-A verified.

### Follow-up work package: WP-EOS1 (issue #125), EOS runtimes on table format v1

- **Scope.**
  1. The span view of item 2, with a test that it aliases the table storage.
  2. Port of `stdg::eos::surrogate_a` to items 3 to 5. Scalar templates (real, complex, dual) and the Euler adapter keep their interfaces.
  3. Port of `stdg::eos::surrogate_b` (PR #83) in the same way. If PR #83 is merged first, the port is part of this package; if not, PR #83 is rebased on it.
  4. Conformance test of item 6 for both runtimes: status equality at every check vector and on the states of L2-V (PR #122); jet deviations printed.
  5. Update of the consumers: `stdg::eos::transport` (`water_viscosity_of_state`), `stdg::heat` closures, the EOS benchmark of `docs/eos/benchmark-protocol.md`.
  6. The indicator `in_transition_band` and its count in the run report (ADR 0035).
  7. README and `docs/eos/` updated.
- **Depends on:** PR #72 merged.
- **Blocks:** the L2 gate, the (A)/(B) decision, WP-S1 (gate M1 uses the liquid table).
- **Acceptance:** the old types are gone from `include/`; one status enum; conformance test passes for both candidates with g++-13 and clang++-18; the benchmark runs on the ported runtimes.
- **Not in scope:** changes of the table layout or of the format; those are ADR 0035 and need a format version.

## Alternatives considered

- **Keep both types with a converter.** Rejected by E1: the functions differ, not the field names.
- **Make the merged runtime the reference and change the format.** Rejected by E2.
- **An owning type per candidate.** Rejected: format v1 already carries both candidates in one structure, and the reader is shared.
- **A threshold on the jet deviation in the conformance test.** Rejected: the review of PR #72 found exactly such a threshold within a factor 1.4 of rejecting a valid table.

## Consequences

- PR #72 merges without the shared view; WP-EOS1 follows it.
- Results obtained with the merged L2-B runtime before the port are results for a different blended fluid in the transition bands and outside the tables. They are not used for the (A)/(B) decision.
- PR #118 and PR #119 keep compiling against the present runtime; WP-EOS1 updates them.
