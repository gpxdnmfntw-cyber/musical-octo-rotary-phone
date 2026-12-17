# Architecture decision records

Each record documents one decision from [PLAN.md](../../PLAN.md) §1 (D1–D13, D15–D40) or the mathematics track in PLAN.md §3b. Content is taken from PLAN.md; where PLAN.md records no alternatives, the record says so. ADR 0017 also draws on the assessment in issue #76. D14 (licence) has no record; see LICENSE and CONTRIBUTING.md.

Format: Title, Status, Context, Decision, Alternatives considered, Consequences.

| ADR | Title | Status | Source |
|---|---|---|---|
| [0001](0001-model-area-averaged-nphase-bn.md) | Model: area-averaged n-phase Baer–Nunziato | Accepted | PLAN.md D1 |
| [0002](0002-implicit-space-time-dg-kinsol.md) | Time coupling: implicit space-time DG slabs with KINSOL | Accepted | PLAN.md D2 |
| [0003](0003-chebyshev-cgl-legendre-lifting.md) | Basis: Chebyshev, CGL nodes, Legendre-test lifting | Accepted | PLAN.md D3 |
| [0004](0004-water-steam-eos-chebyshev-surrogates.md) | Water/steam EOS: IAPWS-IF97 Chebyshev surrogates | Accepted | PLAN.md D4 |
| [0005](0005-interphase-finite-rate-relaxation.md) | Interphase exchange: entropy-consistent finite-rate relaxation | Accepted | PLAN.md D5 |
| [0006](0006-vanishing-phases-regularization.md) | Vanishing phases: residual volume fraction and positivity | Accepted | PLAN.md D6 |
| [0007](0007-geometry-centerline-chebyshev-curves.md) | Geometry: pipes as Chebyshev centerline curves | Accepted | PLAN.md D7 |
| [0008](0008-heat-structures-radial-conduction.md) | Heat structures: 1D axisymmetric radial conduction | Accepted | PLAN.md D8 |
| [0009](0009-chebyshev-native-point-kinetics.md) | Reactor kinetics: Chebyshev-native point kinetics | Accepted | PLAN.md D9 |
| [0010](0010-target-apr1400-dcd.md) | Target: reproduction of APR1400 DCD analyses | Accepted | PLAN.md D10 |
| [0011](0011-serial-v1-element-blocked-layout.md) | Parallelism: serial v1 with element-blocked layout | Accepted | PLAN.md D11 |
| [0012](0012-cpp23-cmake-sundials-minimal-tests.md) | Language and build: C++23, CMake, SUNDIALS, own test harness | Accepted | PLAN.md D12 |
| [0013](0013-autonomous-github-process.md) | Process: autonomous team on GitHub | Accepted | PLAN.md D13 |
| [0014](0014-mathematics-track-theory-manual.md) | Mathematics track: theory manual alongside the code | Accepted | PLAN.md §3b |
| [0015](0015-chebyshev-throughout.md) | Representation: Chebyshev throughout | Accepted | PLAN.md D15 |
| [0016](0016-kinsol-default-tolerances.md) | Solver tolerances: KINSOL defaults only | Accepted | PLAN.md D16 |
| [0017](0017-solver-scaling.md) | Solver scaling: SI unknowns, per-slab scaling at the solver boundary | Accepted | PLAN.md D17, issue #76 |
| [0018](0018-break-flow-critical-flow-junction.md) | Break flow: resolved open end and critical-flow junction | Accepted | PLAN.md D18 |
| [0019](0019-admissibility.md) | Admissibility: hard conditions, reported indicators, $\alpha_{\min}$ | Accepted | PLAN.md D19, issue #65 |
| [0020](0020-decision-authority.md) | Governance: design decisions delegated to the decision authority | Accepted | PLAN.md D20 |
| [0021](0021-dcd-steady-state-target.md) | Target: APR1400 DCD steady state and the 1 % acceptance metric | Accepted | PLAN.md D21 |
| [0022](0022-path-to-dcd-steady-state.md) | Path to the DCD steady state: two gates, steady solve with calibration equations | Accepted | PLAN.md D22 |
| [0023](0023-apr1400-public-data-gaps.md) | APR1400 public-data gaps: modelling assumptions and their effect on the 1 % claim | Accepted | PLAN.md D23, PR #98 |
| [0024](0024-kinsol-convergence-recovery-steady-certificate.md) | KINSOL: what converged means, recovery, pseudo-transient continuation and the steady-state certificate | Accepted | PLAN.md D24, PRs #99 and #110, issue #101 |
| [0025](0025-l1d-detection-floor-certificate-cap.md) | L1-D robustness: trouble triggers, density floor of the extension, certificate cap, D15 exception | Accepted | PLAN.md D25, PR #75 |
| [0026](0026-steady-state-algorithm-of-record.md) | Steady state: staged calibration, null-transient slab size, unshifted linear solve, continuation algorithm | Accepted | PLAN.md D26, PR #123 |
| [0027](0027-nphase-bn-kernels.md) | n-phase BN kernels: dissipation, Dalton face term, lock and drag parameters, status channel, scaling declarations, $\alpha_{\min}$ and conditioning | Accepted | PLAN.md D27, PR #121 |
| [0028](0028-acceptance-checker-rules.md) | Acceptance checker: class C targets, classes, parameter registry, pressure scale, evidence for §4.4 | Accepted | PLAN.md D28, PR #111 |
| [0029](0029-algebraic-accuracy-of-slab-solves.md) | Algebraic accuracy of a slab solve, the round-off solve level, what order tests assert | Accepted | PLAN.md D29, PR #67 |
| [0030](0030-third-party-data-and-sources.md) | Third-party data and sources: what may be bundled and what counts as read | Accepted | PLAN.md D30, PRs #114, #118, #119 |
| [0031](0031-pump-model.md) | Reactor coolant pump: homologous data, D23 amendment and model conventions | Accepted | PLAN.md D31, PR #114 |
| [0032](0032-heat-structures-wall-heat-transfer.md) | Heat structures and single-phase wall heat transfer | Accepted | PLAN.md D32, PRs #118, #119, #120 |
| [0033](0033-wall-friction-form-losses-transport.md) | Single-phase wall friction, form losses and water transport properties | Accepted | PLAN.md D33, PR #119 |
| [0034](0034-eos-table-single-type.md) | EOS surrogate tables: one owning type, one status enum, runtimes ported to format v1 | Accepted | PLAN.md D34, PR #72 |
| [0035](0035-eos-table-constants-and-bands.md) | EOS surrogate tables: the g-row clamp, the transition-band figures of T3 R9.6, and R3V to 700.3 K | Accepted | PLAN.md D35, issue #63, PR #72 |
| [0036](0036-sg-bundle-friction-multiplier-boiling-law.md) | Steam generator bundle: friction multiplier Φ, and the boiling law against the D21/D23 calibrations | Accepted | PLAN.md D36, PR #120 |
| [0037](0037-local-verification-ci-of-record.md) | Process: GitHub Actions is not used; local verification is the CI of record | Accepted (user decision) | PLAN.md D37, PR #127 |
| [0038](0038-conductivity-eq25-range-jumps.md) | Water thermal conductivity: the jumps of IAPWS R15-11 Eq. (25) at its density-range boundaries are kept | Accepted | PLAN.md D38, PR #119 |
| [0039](0039-kinetics-sign-test.md) | Point kinetics: which slab-end values the sign test enforces, and the hand-over from a prescribed to a solved amplitude | Accepted | PLAN.md D39, PR #115 |
| [0040](0040-acceptance-expected-failure-and-magnitudes.md) | Acceptance checker: the missing level interval as a strict expected failure, and the declared parameter magnitudes | Accepted | PLAN.md D40, PR #111 |

Records 0020–0040 are written by the decision authority (D20) and carry their own alternatives and evidence; PLAN.md holds the summary row. Records 0030–0036 are batch B (physics and data). Record 0037 is a decision of the user, recorded by the decision authority. Scripts that reproduce evidence computed for a record are in `evidence/`.
