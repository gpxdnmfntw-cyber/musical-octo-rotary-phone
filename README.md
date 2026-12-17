# stdg: space-time Chebyshev DG system code for area-averaged n-phase Baer–Nunziato flow

stdg is a research code for simulating area-averaged (quasi-1D, along a pipe centerline) n-phase Baer–Nunziato two-phase flow, with liquid water, steam and non-condensable gases as separate phases. It uses implicit space-time discontinuous Galerkin discretisations on Chebyshev bases, coupled to reactor kinetics and heat structures, and targets the reproduction of APR1400 Design Control Document (DCD) analyses, layer by layer.

No multi-phase solver exists yet. The code on the integration branch covers the Chebyshev and nonlinear-solver foundations, single-phase Euler kernels and pipe networks, and the water/steam equation-of-state and decay-heat data that later layers need. The agreed design, layered roadmap and gate criteria are in [PLAN.md](PLAN.md).

## Status

Per layer (layer definitions and gates: PLAN.md §3). "Merged" means merged into `claude/serene-cray-nyaihk`; "in progress" means an open pull request or issue, not yet merged.

| Layer | State | What exists |
|---|---|---|
| L0 Foundations | Complete; gate report pending (`docs/gates/L0.md` not yet written) | Chebyshev algebra (`stdg::cheb`, 1D/2D/3D tensors, typed coefficient/nodal API), centerline curves from 3D points (`stdg::geom`), SUNDIALS/KINSOL integration and Newton–Krylov wrapper (`stdg::solver`), implicit space-time DG for scalar conservation laws (advection, Burgers; `stdg::dg`), Python reference prototype (`prototypes/python/`) |
| L1 Single-phase Euler | Partly merged | Merged: quasi-1D Euler kernels (`stdg::euler`), network format and topology (`stdg::net`), network preconditioner (`stdg::precond`), verification suite and gate definitions (`stdg::verify`, `docs/verification/L1.md`), troubled-cell detection and positivity-preserving implicit subcell fallback for scalar laws (L1-D; Euler in the Python prototype only). In progress: the space-time slab for systems with non-conservative products (L1-B) |
| L2 Water/steam EOS | Partly merged | Merged: reference IAPWS-IF97 (`stdg::eos::if97`), runtime candidate (A) surrogate `s(rho,e)` (`stdg::eos::surrogate_a`) with its Euler adapter, and the neutral EOS benchmark harness (`benchmarks/eos/`, protocol in `docs/eos/benchmark-protocol.md`). Candidate (B) `f(rho,T)` is not yet merged and no candidate has been chosen. In review (#72): IF97 surrogate fitting pipeline for both candidates (`tools/eos_fit/`), table format v1 (`docs/eos/table-format.md`), generated tables (`data/eos/`) and the header-only table reader (`include/stdg/eos/table/`) |
| L2b Kinetics and decay heat | Partly merged | Merged: decay-heat data from ENDF/B-VIII.0 summation (`data/decay_heat/`, `tools/decay_heat/`). In progress: point kinetics, decay heat and poisoning in space-time DG |
| L3 Two-phase BN | In progress | In review (WP-L3, #91): the BN law in the system slab with stiff relaxation, the shared status channel (`stdg::eos_status` in the `SystemLaw` concept), subcell FV rows for systems and the PAD loop (`march_system_subcell`), relaxation indicators (κ, κ⋆); gate report part 1 `docs/gates/L3.md` (Riemann problems, rest states, relaxation, orders, phase appearance/disappearance, water/steam/N₂). Not yet: Edwards–O'Brien blowdown, heated channel with WP-SS, metastable states through the surrogate |
| L4 n-phase BN | Kernels merged | n-phase Baer–Nunziato kernels (`stdg::bn`, `docs/bn.md`): per-phase EOS concept, closure C1, Dalton forces, path-conservative fluctuations with closed-form path integrals, relaxation sources with trace-liquid lock, exact Jacobians; written as a `SystemLaw` for the L1-B slab; in the slab with the PAD loop since WP-L3. No closure correlations yet |
| L5a Heat structures | In progress (WP-HS, issue #96) | Radial conduction in space-time Chebyshev DG as a slab component (`stdg::heat`): rod, pipe wall and multi-layer fuel/gap/clad with exact Jacobian blocks; padded time collocation (order 2N_t + 1 with time-dependent data); material series (UO₂, Zircaloy, SS304/316, alloy 690); single-phase liquid wall heat transfer on the EOS surrogate A with the shared water transport properties (`stdg::eos::transport`) and a named Nusselt correlation (exported `nusselt(Re, Pr, options)`); fluid coupling interface at the padded time nodes (`docs/heat.md`). Depends on WP-FRIC (#119). Not yet: coupling to the Baer–Nunziato slab, kinetics power and Doppler feedback |
| L5b Two-phase closures | In progress (WP-CLOS, issue #92) | The closure set of T9 as pointwise kernels with exact derivatives (`stdg::closures`, `docs/closures.md`): wall heat partition into the three channels of T9-D1 (Gorenflo, Thom, Jens–Lottes behind a named input; saturation cap), wall evaporation process, two-phase wall friction with Φ (D36), interfacial drag, interphase heat and mass transfer in the T2 form, two-pressure saturation temperature, D19 admissibility and the D30 status of every source. Not yet: the hookup into the Baer–Nunziato slab (with WP-L3) and the steady boiling channel |
| L6 | Not started | No code |
| L7 Components | Started early | Merged: the reactor coolant pump (`stdg::pump`): homologous head and torque curves as Chebyshev series in Suter form, shaft dynamics in the time-DG slab, the pump volume node of T6 §8.4 for single-phase stiffened-gas fluid; the generic PWR pump set (INAC 2015, not APR1400 data) is read from a user-supplied file (D30, D31; instructions in `data/pump/`). Not yet coupled to the DG pipes (needs the port-flux face of L1-B). Pressurizer, steam generators, safety injection tanks, valves, trips: not started |
| L8 and later | Not started | No code |

Theory manual (`docs/theory/`): chapters T1–T8 are merged (T6 junctions and critical flow, T7 analytic Jacobians and Chebyshev-structured preconditioners, T8 steady states, pseudo-transient continuation, calibration equations). T9 (wall boiling, two-phase wall friction and interphase closures) is a draft in review (PR #120). Decision D17 (solver scaling) is adopted (PLAN.md §1, ADR 0017) and implemented in `stdg::solver` (`scaling.hpp`, PTC mass, initial-guess counter), `stdg::euler` (`magnitude`), `stdg::precond` (`SlabScaling`) and `stdg::dg` (`SlabSystem`); the L1-B system slab adopts it after #67. The convergence rule of D24 (ADR 0024: `KIN_STEP_LT_STPTOL` is converged only if KINSOL's residual test holds at the returned iterate, otherwise `step_tolerance` or `stalled`) is implemented in the KINSOL wrapper. Decision D19 (admissibility, `in_table`/`extended`/`invalid` semantics, $\alpha_{\min}$) is adopted (ADR 0019). Decision D24 (what a converged KINSOL solve is, recovery after a failed slab, steady-state certificate) is adopted (ADR 0024).

First application goal: the APR1400 full-power steady state within 1 % of the DCD, as defined in `app/apr1400/validation/steady-state.md`; the path to it is in `docs/roadmap-dcd-steady.md`. No plant model runs yet: the gate M1 driver (`app/apr1400/m1/`, WP-S1) builds the network and the geometry checks, and lists the model components that the steady state still needs (`docs/gates/M1.md`). Design decisions are taken and recorded by the decision authority (PLAN.md D20, `docs/decisions/`).

## Repository layout

| Path | Contents |
|---|---|
| `include/stdg/core.hpp` | Common definitions, the shared admissibility status `eos_status` (D19) |
| `include/stdg/cheb/` | Chebyshev algebra: basis, calculus, products, projection, tensors, Legendre-test lifting, typed `coeffs`/`nodal` API, runtime-degree kernels, range certificates (`bounds.hpp`), CGL subcell objects (`subcell.hpp`), Chebyshev → Bernstein positivity enclosure (`bernstein.hpp`) |
| `include/stdg/la/` | Small dense linear algebra |
| `include/stdg/geom/` | Pipe centerline curves from 3D point sets (arc length, tangent, curvature) |
| `include/stdg/dg/` | Implicit space-time DG for scalar laws and for systems with non-conservative products (quasi-1D Euler on pipes, open-end boundary conditions), slab system, block-tridiagonal solve, time marching, admissibility detection and scaling limiter (`troubled.hpp`), subcell FV fallback slab and a-posteriori march (`subcell_slab.hpp`), subcell rows and the PAD loop for systems (`system_subcell.hpp`) |
| `include/stdg/solver/` | KINSOL wrapper, vector adapter, block-Jacobi and dense-LU preconditioning, D17 scaling helper (`scaling.hpp`) |
| `include/stdg/euler/` | Quasi-1D single-phase Euler kernels: state, EOS concept, fluctuations, element residual, dual numbers; wall friction and form losses (`friction.hpp`, `source_kernel.hpp`) |
| `include/stdg/bn/` | n-phase Baer–Nunziato kernels: state, per-phase EOS concept, fluctuations, relaxation sources, law, element residual, monitors, surrogate adapter, slab indicators (`slab_report.hpp`) |
| `include/stdg/net/` | Pipe network input format, topology, components, boundary conditions, time series |
| `include/stdg/jct/` | Junctions and volume nodes of single-phase pipe networks: port kernels (T6), critical-flow junction and open end (D18), `EulerNetwork` (network residual, exact Jacobian, D17 hooks), `NetworkStepper` (KINSOL per slab) |
| `include/stdg/precond/` | Network preconditioner: block-line LU with low-rank couplings, junction Schur complement, reuse, D17 per-slab scaling (`slab_scaling.hpp`) |
| `include/stdg/pump/` | Pump component: homologous Chebyshev curves (`homologous.hpp`), pump model and shaft time-DG rows (`pump.hpp`), pump volume node `PumpNode<Nt>` (`node.hpp`), input report (`input_report.hpp`), scalar helpers for exact Jacobians and complex step (`scalar.hpp`) |
| `include/stdg/steady/` | Steady-state driver (WP-SS): steady residual of a slab (`slab_steady.hpp`), pseudo-transient continuation, D24 certificate, staged calibration and rank check (`driver.hpp`), direct singular-value enclosure of the rank check (`rank_svd.hpp`, ADR 0089), null transient (`null_transient.hpp`), WP-ACC results file (`evidence.hpp`) |
| `include/stdg/eos/if97/` | Reference IAPWS-IF97 and thermodynamic potentials (under `include/stdg/eos/`) |
| `include/stdg/eos/surrogate_a/` | Candidate (A) Chebyshev EOS surrogate `s(rho,e)`, tables, jets, Euler adapter |
| `include/stdg/eos/table/` | Header-only reader, validation and reference evaluator of the IF97 surrogate tables (format v1, both candidates), SHA-256 |
| `include/stdg/eos/transport/` | Transport properties of water (`stdg::eos::transport`): IAPWS 2008 viscosity and IAPWS 2011 thermal conductivity, their Chebyshev surrogates, viscosity in the EOS variables `(rho,e)`; shared by friction and heat transfer |
| `include/stdg/kinetics/` | Chebyshev-native point kinetics: decay-heat data loader, Xe/Sm poisons, DG slab residual and exact Jacobian, bordered coupling, KINSOL march, step guard |
| `include/stdg/verify/` | Exact and manufactured reference solutions and gate helpers for L1 |
| `include/stdg/closures/` | Two-phase closures of T9: wall boiling and heat partition, two-phase wall friction, interfacial drag, interphase heat and mass transfer, saturation point (IF97 pair in `if97_pair.hpp`) |
| `include/stdg/heat/` | Heat structures: radial conduction slab component on an axial mesh of a `geom` centerline that the structure owns (stations and measures, D51), materials, wall heat-transfer closures and the Nusselt function, fluid coupling interface |
| `src/dg/` | Compiled part of `stdg::dg` (slab system, block-tridiagonal) |
| `src/eos/` | IF97 reference implementation, coefficient tables, inverse solves |
| `src/geom/` | Centerline curves and mesh |
| `src/kinetics/` | Decay-heat loader (SHA-256), kinetics model, step guard and eigenvalues, `stdg_pke` driver |
| `src/net/` | Network parsing, build, layout, time series |
| `src/precond/` | Network preconditioner kernels |
| `src/pump/` | Homologous tables, reader and Chebyshev fit; input report; port data from a built network |
| `src/solver/` | KINSOL wrapper, block-Jacobi, dense LU, solver context |
| `src/steady/` | Steady-state driver and results-file writer |
| `tests/` | Test harness (`tests/test_util.hpp`) and one directory of tests per module (`tests/<module>/`; the directory name is the `ctest` label), including `tests/bn/` |
| `benchmarks/closures/` | Cost per call and per derivative evaluation of the two-phase closures (`bench_closures`, WP-CLOS) |
| `benchmarks/eos/` | EOS benchmark harness (`bench_eos`) and report script |
| `benchmarks/perf/` | WP-PERF harness (`bench_perf`): unit costs per element and slab costs with and without preconditioner reuse; run by the workflow `perf.yml`, which reports and never gates |
| `cmake/Sundials.cmake` | Fetches and builds the pinned SUNDIALS; defines `stdg::sundials` |
| `tools/ci/` | `local_ci.sh`, the definition of the CI legs (run by the hosted workflow, optional locally); `merge_ready.sh`, the steward's merge loop; `preflight.py`, the author self-check; checks `check_chebyshev_only.py` (D15), `check_readme_sync.py` (README entries), `gen_decision_index.py` (decision index) |
| `tools/decay_heat/` | Generator for the decay-heat data files (see its README) |
| `tools/pump/` | Normalization, SHA-256 check and low-order fit of a user-supplied homologous pump table |
| `tools/friction/` | High-precision Colebrook reference values for the friction tests |
| `tools/closures/` | Reference values of the closure tests from the T9 reference implementation (`t9_reference.py`) |
| `tools/if97/` | IF97 coefficient check, cross-check against independent implementations, reference evaluator |
| `tools/eos_fit/` | Generator of the IF97 surrogate tables of both candidates (fit, extension, blends, verification, convergence study), with pinned `requirements.txt` (see its README) |
| `tools/poisons/` | Re-derives the ENDF/B-VIII.0 poison constants in `include/stdg/kinetics/poison_data.hpp` |
| `tools/verification/` | Symbolic manufactured-solution generator and checker, with pinned `requirements.txt` |
| `app/apr1400/` | APR1400 application: public plant data (`plant.kv`, provenance in its README), the first primary-loop network `primary.net` (`stdg-net 1`), the gate M1 driver `m1/` (WP-S1; built and tested from `tests/apr1400/`), and validation targets (`app/apr1400/validation/`: `steady-state.md`, the DCD steady-state target values and the 1 % acceptance metric; `targets.json`, the same targets machine-readable; `acceptance.py`, the checker that gives the M1 or M2 verdict; `consistency.py`, section 3 recomputed with the IF97); no steady-state run yet |
| `data/decay_heat/` | Public decay-heat data (ENDF/B-VIII.0 summation), fit and validation reports; provenance in its README |
| `data/pump/` | No data file: citation, transcription instructions, file format and SHA-256 of the user-supplied homologous pump tables (D30, D31) |
| `data/eos/` | Generated IF97 surrogate tables `if97_surrogate_{A,B}.txt` (format v1), build and convergence reports; error table in its README |
| `prototypes/python/` | P0 Python reference prototype of the space-time DG and its recorded results |
| `docs/` | Documentation; see the index below |
| `docs/decisions/` | Architecture decision records |
| `docs/theory/` | Theory manual T1–T5, T8, T9, the L1-D design note `L1D-robustness.md`, and `checks/`, the Python scripts that check the derivations |
| `docs/verification/` | Verification case definitions (`L1.md`) |
| `docs/eos/` | EOS benchmark protocol; surrogate table format v1 (`table-format.md`) |
| `docs/examples/` | Example input files (`docs/examples/net/`: networks) |
| `.github/` | CI workflow (the CI of record; its jobs call `tools/ci/local_ci.sh`), decision-index workflow and pull request template |

## Build and test

Requirements:

- A C++23 compiler. GCC 13 and Clang 18 are the tested compilers (`tools/ci/local_ci.sh` builds both).
- CMake 3.25 or newer.
- Ninja (used by the commands below).
- Network access at configure time: SUNDIALS v7.9.0 is fetched with `FetchContent` from `https://github.com/LLNL/sundials.git` (shallow clone of the tag). The checked-out commit is verified against the pinned SHA (`312fc0f3684f27209ca9dc9249d194436eb41a7a`) and configure fails on a mismatch. Only KINSOL is built (serial, double precision, 64-bit indices, static). See `cmake/Sundials.cmake`.
- Optional: Python 3 with `sympy` and `mpmath` (pinned in `tools/verification/requirements.txt`). If they are missing, the symbolic MMS test `verify_mms_symbolic` is not registered.

```sh
python3 -m venv .venv && .venv/bin/pip install -r tools/verification/requirements.txt
cmake -S . -B build -G Ninja -DPython3_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --timeout 600
```

The build compiles many template-heavy translation units. On a machine with little memory use a low job count (`--parallel 2` or `-j2`) rather than the default.

CMake options:

| Option | Default | Meaning |
|---|---|---|
| `STDG_WERROR` | `ON` | Treat warnings as errors (the warning flags apply to stdg targets only, not to SUNDIALS) |
| `STDG_WITH_SUNDIALS` | `ON` | Fetch SUNDIALS and build the components that need KINSOL. `OFF` skips the fetch |
| `STDG_BUILD_TESTS` | `ON` | Build and register the tests |

Select a compiler with `-DCMAKE_CXX_COMPILER=g++-13` or `-DCMAKE_CXX_COMPILER=clang++-18`. The default build type is `RelWithDebInfo`.

Theory checks (not part of the C++ build or of ctest):

```sh
python3 -m venv .venv && .venv/bin/pip install sympy numpy mpmath scipy
.venv/bin/python docs/theory/checks/t5_run_all.py
.venv/bin/python docs/theory/checks/t8_run_all.py
.venv/bin/python docs/theory/checks/t9_all.py   # needs iapws
```

Some scripts import further packages (for example `iapws` in the T3 checks); install what a script reports as missing. See [docs/theory/README.md](docs/theory/README.md).

## CI

GitHub Actions is the CI of record (D42). Every push to a pull request runs, in parallel, the
source checks, GCC 13 and Clang 18 builds with `-DSTDG_WERROR=ON` and `ctest`, an ASan+UBSan
build, and the tests labelled `slow`; the check `CI ok` sums them up. A pull request is merged
by the merge steward as soon as it is labelled `state:ready-to-merge`, `CI ok` is green on its
head and it has no conflict. The legs are defined in `tools/ci/local_ci.sh`, which also runs
locally (optional):

```sh
tools/ci/local_ci.sh --tier fast     # checks + GCC 13 build + ctest without slow tests
tools/ci/local_ci.sh --tier full     # checks + GCC 13 + Clang 18 + ASan/UBSan, all tests
tools/ci/preflight.py                # author self-check before asking for review (D41)
```

See [CONTRIBUTING.md](CONTRIBUTING.md#ci-of-record-and-the-merge-rule).

## Documentation

- [PLAN.md](PLAN.md): design decisions up to D40 (later decisions are in `docs/decisions/` only), governing equations, layered roadmap, mathematics track, open benchmark items.
- [CONTRIBUTING.md](CONTRIBUTING.md): issue, branch, pull request, CI and gate workflow, code rules.
- [docs/decisions/](docs/decisions/README.md): architecture decision records, one file per decision, with the generated index.
- [docs/process/](docs/process/sessions.md): how the work is split over sessions, the GitHub protocol between them, and the bootstrap prompt of each session (D43).
- [docs/theory/](docs/theory/README.md): theory manual, the mathematical reference the code is reviewed against.
  - [T1 space-time DG](docs/theory/T1-spacetime-dg.md)
  - [T2 n-phase Baer–Nunziato model](docs/theory/T2-nphase-bn.md)
  - [T3 IF97 Chebyshev surrogates](docs/theory/T3-if97-surrogates.md)
  - [T4 point kinetics, decay heat, poisoning](docs/theory/T4-point-kinetics.md)
  - [T5 radial conduction](docs/theory/T5-radial-conduction.md)
  - [T9 wall boiling, wall friction and interphase closures](docs/theory/T9-closures.md)
  - [T8 steady states, pseudo-transient continuation, calibration equations](docs/theory/T8-steady-state.md)
  - [L1-D troubled-cell detection and subcell fallback](docs/theory/L1D-robustness.md) (design note with proofs)
- [docs/roadmap-dcd-steady.md](docs/roadmap-dcd-steady.md): roadmap to the APR1400 DCD steady state (gates M1 and M2, work packages, dependencies); decisions D21 and D22.
- [docs/gates/M1.md](docs/gates/M1.md): gate M1 report (WP-S1): primary side, with the secondary side imposed and the walls in their steady limit; comparison table, missing model components.
- [app/apr1400/validation/steady-state.md](app/apr1400/validation/steady-state.md): DCD full-power steady-state target values with sources, the acceptance metric, and the assumptions for unpublished data (D23, D31, D32, D36).
- [app/apr1400/validation/acceptance.md](app/apr1400/validation/acceptance.md): the acceptance checker, the target file and the results file format; tests in `tests/acc/` (ctest `acc_*`, Python 3 standard library only).
- [docs/dg.md](docs/dg.md): implicit space-time DG slab for scalar conservation laws (L0-D).
- [docs/dg-systems.md](docs/dg-systems.md): space-time DG slab for systems with non-conservative products; quasi-1D Euler on pipes with open ends (L1-B).
- [docs/solver.md](docs/solver.md): KINSOL backend and Newton–Krylov wrapper (L0-C).
- [docs/kinsol-best-practices.md](docs/kinsol-best-practices.md): KINSOL 7.9.0 best practices (globalization, scaling, stopping, forcing terms, preconditioner reuse, PTC) with source-line citations, and the audit of the stdg wrapper and call sites.
- [docs/euler.md](docs/euler.md): quasi-1D Euler kernels (L1-A).
- [docs/bn.md](docs/bn.md): n-phase Baer–Nunziato kernels (WP-BN), with the D27 rulings.
- [docs/friction.md](docs/friction.md): single-phase wall friction, form losses and water transport properties (WP-FRIC).
- [docs/net-format.md](docs/net-format.md): network input format `stdg-net 1` (L1-C); examples in [docs/examples/net/](docs/examples/net/).
- [docs/precond.md](docs/precond.md): network preconditioner (L1-E).
- [docs/jct.md](docs/jct.md): junctions, volume nodes, open ends and critical-flow junctions of single-phase pipe networks (WP-JCT).
- [docs/pump.md](docs/pump.md): pump component (WP-PUMP): homologous curves, shaft, pump volume node, adapter requirements.
- [docs/steady.md](docs/steady.md): steady-state driver: continuation to the steady root, certificate, staged calibration, null transient, results file (WP-SS).
- [docs/heat.md](docs/heat.md): heat structures, materials and wall heat transfer (L5a, WP-HS).
- [docs/closures.md](docs/closures.md): two-phase closures of T9 (WP-CLOS): wall boiling, two-phase friction, drag, interphase heat and mass transfer; D30 status of the sources.
- [docs/kinetics.md](docs/kinetics.md): point kinetics, decay heat and poisoning (L2b-PK).
- [docs/verification/L1.md](docs/verification/L1.md): L1 verification cases, norms and orders.
- [docs/eos/benchmark-protocol.md](docs/eos/benchmark-protocol.md): EOS benchmark protocol.
- [docs/eos/surrogate-verification.md](docs/eos/surrogate-verification.md): EOS surrogate verification suite (L2-V, `tests/eos_surrogate/`, `tools/eos_verify/`).
- [data/pump/README.md](data/pump/README.md): homologous pump data: source, transcription, format, SHA-256.
- [docs/eos/table-format.md](docs/eos/table-format.md): IF97 surrogate table format v1 (normative for the L2 runtime evaluators); [data/eos/README.md](data/eos/README.md) and [tools/eos_fit/README.md](tools/eos_fit/README.md): the generated tables and their generator.
- [data/decay_heat/README.md](data/decay_heat/README.md) and [tools/decay_heat/README.md](tools/decay_heat/README.md): decay-heat data and its generator.
- [prototypes/python/RESULTS.md](prototypes/python/RESULTS.md): Python prototype results.

## Design rules

- **Chebyshev throughout (D15).** Every stored or exchanged polynomial is a Chebyshev series built with `stdg::cheb`; nonlinear terms are evaluated only at (padded) CGL nodes. One exception (D25): the subcell fallback evaluates its flux at subcell averages, which stay internal to the residual. Enforced by `python3 tools/ci/check_chebyshev_only.py .` in CI and the PR checklist.
- **KINSOL default tolerances only (D16).** Nonlinear stopping uses KINSOL defaults; no hand-picked tolerance gates in library defaults or tests. Conditioning and positivity indicators are reported, not used to reject, unless the quantity is exactly invalid.
- **SI everywhere, per-slab solver scaling (D17).** Unknowns are stored in SI units; the solver scaling is two diagonal vectors recomputed for every slab: `u_scale` from the acoustic magnitude of the slab-start state, `f_scale` from the predictor residual with a round-off floor. No reference Mach number, velocity or pressure.
- **Admissibility (D19).** A state is rejected only on an exact condition: non-positive area, volume fraction or mass, a non-finite value, EOS status `invalid`, or $c^2\le0$. Negative pressure is admissible where the EOS is valid. `extended` states and $\alpha_k<\alpha_{\min}$ are counted and reported. $\alpha_{\min}$ is a model input (default $u^{1/3}$).
- **Converged means KINSOL's residual test at the returned iterate (D24).** `KIN_STEP_LT_STPTOL` is converged only if the residual, evaluated at the returned iterate, passes KINSOL's own test; the step test never certifies convergence. Solver numbers that cannot change what is accepted (Krylov sizes, PTC parameters, retry counts) are path parameters: listed, reported when used, never asserted in tests. A steady state is certified when a solve of the steady residual, scaled at the state itself, returns at the initial guess.
- **Two solve levels, no tolerance in tests (D29).** A slab is accepted at $u^{1/3}$ of its predictor residual (D16, D17); the algebraic error is of the order of $u^{1/3}$ times the change over the slab. The `roundoff` level repeats the solve until KINSOL returns at the initial guess; gate evidence for a design order is computed at that level. No test changes a tolerance to recover an order.
- **Decisions of 2026-12-16 on open pull requests (D25–D28).** L1-D: only exact admissibility conditions flag an element, $\rho_0=u^{1/3}U_\rho$ (ADR 0025). Steady state: staged calibration, null-transient slab size from the state, bordered line solve (ADR 0026). BN kernels: dissipation, lock and drag parameters, $\alpha_{\min}$ as a conditioning parameter (ADR 0027). Acceptance checker: class C targets gate, admissible intervals, evidence for the steady-state conditions (ADR 0028).

## README upkeep

`python3 tools/ci/check_readme_sync.py .` (CI job `readme-sync`) fails if this file does not mention a module, top-level header, source or benchmark directory, document, `docs/` subdirectory, gate report or CMake option. It checks presence only; accuracy of the entries is checked in review.

## Licence

MIT, see [LICENSE](LICENSE). Bundled data must be public and MIT-compatible; see [CONTRIBUTING.md](CONTRIBUTING.md).
