# 0053. Offline and online: the model package, certified initial-condition snapshots, and what a frame may still do

Status: Accepted

Source: user requirement of 2026-12-17 ("Steady state initialization can be offline. Push more things to offline if you can."); ADR 0052; ADR 0051; PR #145

Summary: **Everything that can fail, iterate without a bound or depend only on the plant model is done offline; a frame does counted work only.** Offline, per plant model and profile, a tool builds a *model package* (geometry series, meshes, transfer operators of D51, EOS and closure tables, pump fits, kinetics and decay-heat constants, network structure, calibrated parameters, unit costs) and a library of *IC snapshots*: steady states at declared operating points, solved and calibrated with the driver of WP-SS on the production discretization, each carrying the state, the calibrated parameters, the D24 certificate, the null-transient evidence and its provenance. Online, start-up loads a package and a snapshot, checks hashes and admissibility, re-evaluates the certificate test with the online code (one residual and one scaling, no solve) and builds the first factorization; a snapshot that fails is rejected, not repaired. Calibration, rank checks, continuation, certification, the `roundoff` level, fitting and table generation never run in a frame. A *restart* snapshot (any accepted state, written online) restores a run exactly and is not a certified steady state. ADR 0053.

## Context

- ADR 0052 makes a bounded cost per frame a requirement and removes the pseudo-transient retry, the `roundoff` level and every steady solve from the frame path.
- The steady state is today the most expensive and the least certain computation of the project: the wrapper continuation fails on the test loop, Algorithm 4.8 needs 40 to 47 pseudo steps and 145 to 173 Newton iterations (PR #145, `docs/steady.md`), calibration can end `unsolvable` (D26, D47), a rank check can end without a verdict (D49), a certificate can end `not_certified` or `stalled` (D24, D48).
- Training simulators start from stored initial conditions. That practice is stated here as the user's direction and as common knowledge of the field, not from a source read for this record.
- Several things are already offline: the EOS surrogate tables (D4, D34, D35), the decay-heat group fits (D9), the transport-property surrogates (D33), the critical-flow surface G_c (D18).
- ADR 0051 defines heat structures on centerline curves with exact transfer operators between a structure and a fluid channel, and notes that the common case must cost nothing online.

## Decision

### 1. The rule

A computation belongs offline if at least one holds:

1. it can fail in a way a frame cannot recover from within its budget (calibration, certification, a rank check, a fit);
2. it iterates without a counted bound (continuation, repeated solves to round-off);
3. its result depends only on the plant model, the profile and the data, not on the state.

A frame does only: sample the inputs, form the predictor, evaluate residuals and tangent products, refresh a linearization and a factorization under the budget, apply stored operators, check admissibility, accept. Start-up is not a frame: it may take seconds, may refuse to start, and does all allocation.

### 2. Item by item

| Item | Where | Decision |
|---|---|---|
| Steady state, calibration (stage 1, stage 2), rank check, certificate, null transient | offline | The driver of WP-SS with its defaults (D26, D45 to D49) runs in the offline tool only. The result is an IC snapshot (§4). Online there are no calibration unknowns: the calibrated parameters are constants read from the snapshot. |
| Discretization of the steady solve | offline | The snapshot is a root of the steady residual of the discretization that will run online (profile, degree, elements). A state of another degree is never projected into a snapshot: a projected state is not a root and would start a transient. The verification-profile solution is computed as well and the differences on the D21 quantities are stored (ADR 0052 §2.4). |
| EOS surrogate tables | offline (as now) | Unchanged (D34, D35). The package refers to a table by identifier and SHA-256 and verifies it at load with the stored check vectors. |
| Geometry: centerline fit, arc length, tangent, curvature, breakpoints, A(s), D_h(s), the gravity potential, element fields | offline | Stored as the Chebyshev series the kernels use (D7, D15). The loader does not fit curves. |
| Heat-structure geometry and transfer (D51): stations and measures, restriction and projection operators per attachment, radial operators per layer stack | offline | Stored per attachment. A `coincident` attachment stores no operator, as D51 says. Consistent with ADR 0051: the operators are those of `stdg::cheb`, computed once. |
| Reference-element operators: differentiation, lifting, time matrices, padding and projection, subcell operators | compile time or first use | Functions of N only. They are not in the package. They must be built before the first frame; WP-PERF checks that none is rebuilt per slab. |
| Network structure: layout, offsets, block sizes, Schur ordering, workspace sizes | start-up, from the package | Depends on topology only. Computed and allocated once at load. No symbolic work and no allocation in a frame. |
| Preconditioner | start-up and online | No part of it is independent of the state. The first factorization is built at start-up at the snapshot state and is then held and refreshed under the budget of ADR 0052. Factors are not stored in a snapshot: they are derived, large and tied to a build. |
| D17 magnitudes U, B and T | online | State dependent. Whether T may come from a held linearization is with the ruling on issue #91 (ADR 0052 §6.4). |
| Pump homologous curves | offline | The fit (D31) is done offline; the package holds the Chebyshev coefficients, the fit degree, the fit error and the hash of the table it came from. The package is built on the user's machine from the user-supplied table; D30 governs what is committed to the repository, and a package is not committed. |
| Kinetics and decay heat: group constants, decay-heat group fits, feedback coefficients, poison constants | offline | In the package with provenance (D9, D30). The equilibrium of precursors and poisons at the operating point is part of the snapshot state. |
| Closures | per closure | A closure that is an explicit function with a fixed operation count stays a kernel. A closure with an implicit equation or an unbounded loop is either replaced offline by a Chebyshev surrogate with a reported error (D15) or keeps a counted bound with a defined result at the bound. Which one is ruled per closure through the design brief of its work package (WP-CLOS, WP-FRIC, EOS). Explicit friction (D33) and the tabulated G_c (D18) already conform. |
| Unit costs of the target machine | offline, per machine | The benchmark harness of WP-PERF writes the unit costs; start-up reads them and reports the implied worst-case frame time against the frame period. It refuses nothing on that ground: it reports. |
| Scenario inputs: operator actions, boundary series | online | Sampled at frame boundaries (ADR 0052 §6). |

### 3. The model package

1. One package per plant model and profile. It is a directory with a manifest and members. The manifest is JSON and holds: format version; model name; profile (degree, frame period, budgets); for every member its role, shape and SHA-256; the provenance of every input (file, hash, source statement as D30 requires); the code commit and the compiler that built it; the unit round-off convention (the one of `stdg/solver/scaling.hpp`).
2. Numbers that the solver computes with are stored so that reading returns the same bits that were written. The serialization (binary members with explicit shape and byte order, or hexadecimal floating-point text) is chosen in the design brief of WP-OFFLINE under that constraint.
3. The identifier of a package is the SHA-256 of its manifest.
4. A package is a build product. It is not committed, and it may contain data derived from user-supplied sources.
5. The loader verifies the format version and every hash before use and builds the model from the package alone. A mismatch is a start-up error with the member named.

### 4. IC snapshots

A snapshot is one file, JSON for the metadata with the state as a member under the rule of §3.2. It carries:

| Group | Content |
|---|---|
| Identity | format version; kind (`ic` or `restart`); the identifier of the package it belongs to; a name and the operating point (power, flow, pressure, levels, pump speeds) |
| State | every slab-start trace of every component as its Chebyshev coefficients: pipes, nodes, heat structures, kinetics (amplitude, precursors, poisons), pumps; the time; the boundary data it was solved with; α_min and the other declared model inputs |
| Parameters | the calibrated parameters by their registry names (D28) with their admissible intervals, and the border multipliers of D46 |
| Certificate (`ic` only) | the D24 §6 certificate as written by the driver (D48): status, the number of repeated solves, max \|G_i\|/(γ_n T_i), the factorization report (D47), the rank check (D49) |
| Evidence (`ic` only) | the D21 evidence file of the run or its hash; the null-transient result at the frame period of the profile (duration, initial-guess returns, drift per quantity); the differences to the verification profile |
| Provenance | code commit, compiler, date, the options of the tool, the D23 assumption set |

Rules:

1. An `ic` snapshot is written only for status `certified`. A run that ends otherwise writes its evidence file as D48 says and no snapshot.
2. The library of a plant model is a set of `ic` snapshots at declared operating points. Which points (for example full power, part loads, hot zero power) is an input of the plant model, not of the library format.
3. **Validation at load**, in this order, each failure a start-up error unless stated:
   1. format version, package identifier, hashes;
   2. every state admissible (D19) at the nodes the solver evaluates; parameters inside their intervals (D28);
   3. `ic` only: the steady residual is evaluated once at the state with the online code and the D17 scaling at that state, and KINSOL's initial-guess test is applied to it. No solve is started. The ratio max |G_i|/(γ_n T_i) is reported next to the stored one;
   4. the first factorization is built; a zero or non-finite pivot is an error (D16).
4. If check 3 fails, the snapshot is rejected. It is not repaired online, because a repair is a steady solve and can fail. A caller may load it explicitly as `not_certified`; the status is then shown with every result. Check 3 can fail for a snapshot that was certified by another build, since residual entries differ by rounding between compilers; that is why the ratio is reported and why a library is rebuilt with the build that will use it.
5. A `restart` snapshot is any accepted state written by the frame driver, with the frame counters. Loading one rebuilds the factorization at that state, so every run from the same restart snapshot gives the same states. It is not a certified steady state and carries no certificate.

### 5. What remains per frame

After this split the frame path of ADR 0052 §5 contains, at level 0 and with smooth data: one predictor residual for B; per Newton iteration one residual and, per Krylov iteration, one tangent product and one application of the held factors; the admissibility checks; the acceptance. A refresh adds one assembly and one factorization, at most as often as the budget allows. From the unit costs of ADR 0052 E1 for the 121-element single-phase network this is about 5 ms at N = 2 and 11 ms at N = 3 for four Newton iterations with two Krylov iterations each, and 21 ms and 101 ms for a full refresh. These are projections from measured unit costs, not measured frames; WP-PERF replaces them by measurements.

## Alternatives considered

- **Solve the steady state at start-up.** Rejected: minutes of work with several ways to fail, in front of the user, for a result that is the same every time.
- **Repair a snapshot that fails its check.** Rejected: the repair is the solve that was moved offline. Loading as `not_certified` on request covers the case where the user wants to proceed.
- **Project the verification-profile steady state onto the production discretization.** Rejected: it is not a root of the production residual, so the simulator would start with a transient and with a state that no certificate describes.
- **Store factorizations in the snapshot.** Rejected: derived data, of the size of the Jacobian, valid for one build; building it at start-up is one bounded step.
- **One package for all profiles.** Rejected: meshes, operators and budgets differ per profile, and the identifier must pin what a snapshot was solved on.
- **Commit packages or snapshots to the repository.** Rejected: build products, and they may hold data derived from sources that D30 keeps out of the tree. Small synthetic packages for tests are generated by the tests.
- **A generic container format chosen here.** Left to the design brief: the constraint that matters (bit-exact numbers, hashes, a versioned manifest) is fixed, the encoding is an implementation choice with no effect on any result.

## Consequences

- New work package WP-OFFLINE: the offline tool (`tools/` or `app/`), the package and snapshot writers and loaders, the validation of §4.3, tests with a generated package of the WP-SS loop case: a snapshot loads, passes check 3, and a null transient of frames returns at the initial guess; a snapshot with one coefficient changed is rejected; a restart snapshot reproduces a run bit for bit.
- WP-SS and the M1 driver (PR #153) are the offline tool's solver. Nothing changes in them for M1; writing a snapshot is added by WP-OFFLINE.
- D26, D45 to D49: scope stated as offline. No change to their content.
- ADR 0051: its operators are package members; no change to its content.
- WP-CLOS, WP-FRIC, the EOS choice: the design brief states, per closure, explicit or bounded or surrogate.
- The acceptance checker (D28) is unchanged and runs offline on the evidence file.
- Open for the user: the list of operating points of the IC library, and whether packages and snapshots must be portable between machines of different builds (this record assumes a library is rebuilt per build).
