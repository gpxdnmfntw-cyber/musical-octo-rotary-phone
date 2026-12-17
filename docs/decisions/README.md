# Architecture decision records

Each record documents one decision from [PLAN.md](../../PLAN.md) §1 (D1–D13, D15–D29) or the mathematics track in PLAN.md §3b. Content is taken from PLAN.md; where PLAN.md records no alternatives, the record says so. ADR 0017 also draws on the assessment in issue #76. D14 (licence) has no record; see LICENSE and CONTRIBUTING.md.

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

Records 0020–0029 are written by the decision authority and carry their own alternatives and evidence; PLAN.md holds the summary row.
