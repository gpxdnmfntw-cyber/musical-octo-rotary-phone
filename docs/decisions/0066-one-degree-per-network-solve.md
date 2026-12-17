# 0066. One polynomial degree per network solve

Status: Accepted

Source: issue #87 (ruling request 6 of PR #150), issue #89 (design-brief item B6), ADR 0052 §2

Summary: **All pipes of one network solve have the same degree N; `SystemSlab` gets no separate time degree now.** The `degree` key of a pipe stays in `stdg-net 1` as the default of a pipe that is solved alone; a network takes its degree from the run (the profile, ADR 0052 §2.1), and the builder accepts a file with mixed degrees when the run names the network degree. `app/apr1400/primary.net` is run at N = 4 for gate M1 with the tube bundle refined in h instead of p. A time degree separate from the space degree is added by a recorded decision when a gate shows that it is needed. ADR 0066.

## Context

- `dg::SystemSlab<Law, N>` uses N in space and in time, and all ports of a node share one padded time grid. PR #150 therefore rejects a file with mixed degrees; `primary.net` declares TUBES1 and TUBES2 with degree 6 and the test overrides all to 4 after parsing.
- ADR 0052 §2.1: the degree of a pipe in a net file is the verification default, and a profile may set one degree for the whole network. The production profile uses one degree N_p.
- WP-S1 proposes N = 4 everywhere with `h_max` 0.6 on the tubes, and the calibrated parameters at two resolutions (T8 R12).
- A separate time degree is an R2 change of the slab kernel on the critical path of M1, L3 and WP-PERF. No measurement shows that M1 needs p-refinement of one pipe.

## Decision

1. One degree per network solve, in both profiles.
2. The network degree is an input of the run (`NetworkOptions`, later the profile). If the run gives none, the pipes must agree, and a mixed file is an input error that names the two pipes. If the run gives one, the `degree` keys are ignored and the report says so.
3. `SystemSlab` is not given a separate time degree by WP-JCT or WP-S1.
4. `primary.net`: TUBES1 and TUBES2 go to `degree 4` with `h_max 0.6` (PR #153 makes the data change, design-brief item B6). `test_jct_apr1400` then needs no override.
5. Resolution studies of a network vary N for the whole network and `h_max` per pipe.

## Alternatives considered

- **A time degree separate from N in `SystemSlab`.** Deferred: cost and risk on the shared kernel without a measured need.
- **Mixed space degrees with ports interpolated to a common time grid.** Rejected: the conservation identity of T6 Prop. 4.2 uses one set of padded nodes for both sides of a port.

## Consequences

- PR #150: item 2 replaces the rejection message and the override in the test.
- PR #153: item 4.
- ADR 0052 §2.1 is unchanged.
