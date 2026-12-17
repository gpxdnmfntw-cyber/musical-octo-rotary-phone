# 0083. `EulerNetwork`: the slab-start and port-loss accessors that `NetworkSteady` needs are added in P1

Status: Accepted

Source: issue #168 (open item 1 of PR #173), review 6386094314 of PR #173 (N2), ADR 0068 §1, §2 and §5.1, ADR 0041 §4, issue #166

Summary: **The two accessors go into the pull request of P1 (issue #166), not into PR #150 and not into PR #173.** P1 already changes `jct::EulerNetwork` as an R2 pull request of the owner of that header. PR #150 keeps its re-review of the fix diff only; PR #173 stays a new leaf header of risk R1 and merges on `accept()` with its rule of constant boundary data. A follow-up of WP-NSS switches to the accessors when P1 is merged. ADR 0083.

## Context

- PR #173 asks for (i) a `set_slab_start(U)` that writes the slab start without advancing the network clock, and (ii) a setter of a port loss coefficient K. It uses `EulerNetwork::accept(e₀ ⊗ w)` meanwhile, which is exact for the slab start and advances the clock by dt = 2 per evaluation; its constructor therefore rejects boundary data that depend on time.
- Review 6386094314, N2: two more side effects of `load()`: the network is left at the last evaluated w, and `star_statistics().sign_changes` counts every evaluation at the ports with u* ≈ 0.
- ADR 0068 §5.1: `NetworkSteady` "changes no header of `stdg::jct`; what it needs from the network it asks of PR #150 or P1 as accessors." ADR 0068, alternatives: P1 was kept out of PR #150 because that pull request is in its fix round and its re-review is of the fix diff only (ADR 0041 §4).
- PR #150 is at `4c6437e` with the fixes of B1 and B2 pushed and its one re-review outstanding. P1 has a design brief on issue #166 and no pull request yet. P4 (PR #153) depends on P1, P2 and P3.
- A steady state needs constant boundary data in any case. The K setter is needed when a loss coefficient is a calibrated parameter, which is first the case in P4.

## Decision

1. **P1 adds both accessors** to `jct::EulerNetwork`, with a test each:
   - the slab start: writes the pipe traces, the node states and the start values of the condensed port solves exactly as `accept` does for the same U, changes neither the clock nor dt nor any statistic, and reports an inadmissible state as `accept` does (`dg::InadmissibleState`, ADR 0019);
   - the port loss: writes the K of ADR 0033 of one port of one connection, the same quantity that `loss_derivative` differentiates; the reference area is not changed.
   The names are P1's. The signatures are posted on issue #166 before the code, so the follow-up of item 4 can be written against them.
2. **PR #150 is not changed for this.** Nothing is added to its fix round.
3. **PR #173 is not held for this** and edits no header of `stdg::jct`. It keeps `accept()` and the constructor check. `docs/steady.md` §10 states the side effects of review item N2: the clock, the network left at the last evaluated state (why `load(w)` precedes a null transient), and the sign-change counter.
4. **Follow-up of WP-NSS**, one R1 pull request after P1 is merged: `NetworkSteady::load` uses the slab-start accessor; `set_parameters` of a loss coefficient uses the setter; the loss-column test sets K on one network instead of building several. The check of constant boundary data stays: it is a property of a steady state, not of `accept`.
5. **P4 uses the accessors**, not `accept`, for every solve whose result is gate evidence.

## Alternatives considered

- **Add them to PR #150.** Rejected: new interface in a fix round widens the one re-review and delays P0, on which P1 to P4 all wait.
- **Add them in PR #173.** Rejected: it would change a header of `stdg::jct` owned by WP-JCT, contradict ADR 0068 §5.1 and raise the pull request to R2.
- **A pull request of its own between #150 and P1.** Rejected: one more R2 review of the same header, while P1 is about to change it.
- **Hold PR #173 until P1.** Rejected: `accept()` is exact, and no M1 input depends on time in the steady solve.

## Consequences

- Issue #166 (P1): item 1. PR #173: item 3. A follow-up issue of WP-NSS carries item 4 together with the items of ADR 0084 and ADR 0085.
