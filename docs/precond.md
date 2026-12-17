# Preconditioning module (`stdg::precond`, WP L1-E, #44)

This module implements the network preconditioner that T1 recommends from L1 on (T1 Rem. 5.5, remedy 1; T1 §10 item 1; PLAN.md D2). For one Newton iteration it is a direct solve of the assembled, frozen slab Jacobian of a pipe network, including the pseudo-transient shift. It combines:

- a block-tridiagonal LU per pipe with low-rank inter-element couplings;
- a Schur complement on the junction, 0D-volume and boundary unknowns;
- a bordered extension for global scalars (point kinetics, D9);
- the cyclic correction for periodic pipes.

The module has no SUNDIALS dependency. Only the KINSOL glue `network_preconditioner.hpp` (target `stdg::precond_kinsol`) needs SUNDIALS.

## API

| Header | Content |
|---|---|
| `low_rank.hpp` | `LowRank` (M = L R) and `compress()`, a rank-revealing factorization by column-pivoted modified Gram–Schmidt with reorthogonalization |
| `block_line.hpp` | `BlockLine`: K dense element blocks of size b, couplings `lower(i)`/`upper(i)` as `LowRank`; `factorize(shift, active)`, `solve_in_place`, `apply_add`, `scale`, `stats()` (growth, pivot ratio, flops) |
| `network.hpp` | `NetworkStructure` (pipes, nodes, attachments, globals), `NetworkMatrix` (blocks, `apply`, `scale`, `to_dense`), `equilibrate_ruiz`, `NetworkSolver` (`factorize(shift)`, `solve_in_place`, `schur_size`, `stats`) |
| `reuse.hpp` | `JacobianReuse`, `ReuseMode`, `SetupAction` |
| `network_preconditioner.hpp` | `NetworkPreconditioner`: `install(NonlinearProblem&)` sets `prec_setup_shifted` and `prec_solve`. Also `begin_solve(dt)`, `ScalingMode {none, ruiz, user}` and `refine_steps` |
| `slab_scaling.hpp` | D17 per-slab scaling (PLAN.md D17, ADR 0017): `SlabScaling::compute(J, U, r0, groups, n_ops)` computes T = \|J\|·U (`NetworkMatrix::abs_apply`), B from the predictor residual per group, the KINSOL scales and the PTC mass T/U (`apply`, `ptc_mass`), and the preconditioner equilibration with (T, U) (`equilibration(row, col)`: rows 1/T, columns U, powers of two); `network_residual_groups(J, fields)` |

**Unknown layout** (element-blocked, ADR 0011):

```
[ pipe 0 elements | pipe 1 | ... | node 0 | node 1 | ... | globals ]
```

A *node* is a small group of interface unknowns. An *attachment* couples the first or last element of a pipe to a node, with the two blocks `attach_in` (b × n_j) and `attach_out` (n_j × b). `border()` is the dense block over [nodes, globals]. `global_col(p)` and `global_row(p)` couple every element of pipe p to and from the globals.

L1-C (network layout) produces a `NetworkStructure` from its graph. L1-B (Euler slab) fills the blocks. The face couplings are rank m(N+1) = trace ⊗ lifting (T1 Prop. 5.2b), so `face_rank = m(N+1)`.

## Algorithm

**Line.** The line is factored by block LU in natural order, with partial pivoting inside each block:

```
D_{i+1} = B_{i+1} - L_{i+1}^L [ (L_{i+1}^R W_i) U_i^R ],   W_i = D_i^{-1} U_i^L
```

The flops per element are (2/3)b³ + 4b²r + 4br², so the ratio to block-Jacobi is 1 + 6r/b + 6(r/b)². T1 quotes the leading part 1 + 6r/b. With dense Schur updates the ratio is 7. Measured on the model count for m = 3, N = 3 (b = 48, r = 12): 2.76, against 2.875 per element.

**No pivoting between blocks.** Exchanging block rows creates fill in the second block superdiagonal and destroys the low-rank structure. Instead, the factorization reports the block growth max|D_i|/max|B_i| and the pivot ratios, and never rejects on them (D16). `refine_steps` adds iterative refinement against the unfactored matrix. In a weak-diagonal test with block growth 20, one step lowered the backward error from 2.9e-16 to 1.4e-17.

**Network.** For T = diag(lines) and border B = [nodes, globals, last element of each periodic pipe]:

```
S = A_BB - R T^{-1} C
```

C and R are kept in factored form, so assembling S costs rank(C) line solves per pipe: n_j per attached node, g for the globals, and r_L + r_U ≤ 2m(N+1) for a periodic wrap. S is dense and factored by LU with partial pivoting. Without periodic pipes, the Schur size is (node unknowns) + (globals), independent of K. The cost is O(K) per pipe. In the tests, both the line flops and the Schur flops double exactly when K doubles.

## Jacobian reuse (D16: no tuned thresholds)

KINSOL decides *when* a setup happens:

- at the first iteration of each `KINSol` call;
- every `msbset` iterations (KINSOL default 10);
- after a linear-solver failure.

`JacobianReuse` decides *what* the setup does:

- **`ReuseMode::every_setup`** (default): every requested setup reassembles.
- **`ReuseMode::across_solves`:** the first setup of a new solve (`begin_solve(dt)`, the next slab) reuses the previous Jacobian if dt is exactly the same. It refactors with the new pseudo-transient shift if the shift differs. Any further setup that KINSOL requests in the same solve reassembles. A change of the shift alone costs one factorization, not an assembly.

Limitation: inside the wrapper's PTC loop, every pseudo step is a new `KINSol` call that `begin_solve` does not see. Those setups therefore reassemble.

## Low-Mach scaling

The test is `test_precond_lowmach`. It solves a backward-Euler, upwind-flux 1D Euler step in SI conservative variables (air, 1 bar). The material CFL is 1, so the acoustic CFL is 1 + 1/M. K = 24 elements of 4 cells give b = 12 and coupling rank 3. The table compares three cases:

- unscaled;
- physical scaling: columns by U_ref = (ρ, ρc, ρc²), rows by dt/U_ref;
- Ruiz, 4 sweeps.

cond₁ is the condition estimate. The backward and forward errors are measured in reference units.

| Mach | cond₁ none / phys / Ruiz | backward none / phys / Ruiz | forward none / phys / Ruiz |
|---|---|---|---|
| 0.5 | 1.2e11 / 1.4e2 / 1.5e2 | 9.1e-16 / 7.1e-17 / 1.6e-16 | 1.4e-14 / 1.4e-15 / 3.3e-15 |
| 0.1 | 5.8e10 / 1.6e3 / 1.9e3 | 3.7e-15 / 1.0e-16 / 1.7e-16 | 1.7e-13 / 2.1e-15 / 8.3e-15 |
| 1e-2 | 2.7e10 / 7.8e4 / 4.3e4 | 1.4e-14 / 1.4e-16 / 1.7e-16 | 1.0e-11 / 3.0e-14 / 6.0e-14 |
| 1e-3 | 3.4e10 / 1.1e6 / 6.5e5 | 2.1e-13 / 1.4e-16 / 1.3e-16 | 9.2e-10 / 2.6e-13 / 1.1e-12 |
| 1e-4 | 3.5e11 / 1.2e7 / 9.1e6 | 2.3e-12 / 1.4e-16 / 2.2e-16 | 1.2e-7 / 3.0e-12 / 9.3e-12 |

- **Without scaling.** The condition number is dominated by the unit disparity (about 1e11). Partial pivoting then picks pivots by SI magnitude. In reference units the solve loses backward stability roughly in proportion to 1/M (2.3e-12 at M = 1e-4), and the forward error reaches 1e-7.
- **With scaling (physical or Ruiz).** The solve is backward stable (≤ 2.2e-16) at every Mach number, and the forward error stays at about cond · eps.
- **What scaling does not remove.** The conditioning that remains grows like 1/M² down to M = 1e-2 and like 1/M below that. It is intrinsic to the discretization: acoustic CFL 1/M and upwind dissipation scaled by c (Guillard & Viozat 1999). A preconditioner cannot remove it. Low-Mach fluctuations (L1-A) change the matrix itself.

Recommendation:

- Use `ScalingMode::user` with `SlabScaling::equilibration` (rows 1/T, columns U, from the slab start; PLAN.md D17), or `ScalingMode::ruiz`, which needs no physics input and gives the same quality.
- Set KINSOL's scales with `SlabScaling` through the scaling hook: `u_scale = 1/U`, but `f_scale = 1/max(B, 100 γ_n T/u^(1/3))`, **not** the acoustic magnitude (D17, issue #76: acoustic residual scaling lets the default tolerance accept pressure errors of 0.35–2400 ρu² at M = 1e-3…1e-4 and freezes slow slabs). The KINSOL tolerances stay at their defaults. Changing `f_scale` does not change the spectrum of the preconditioned operator (KINSOL passes it as both Krylov scalings), so the conditioning results above are unaffected.
- The conditioning statement holds at fixed acoustic CFL; at fixed material CFL the condition number grows like 1/M (issue #76, section 3).

## KINSOL results

`test_precond_kinsol` solves F(u) = M u + γu³ − r on a tree network with 7 globals (n = 533) and strong inter-element coupling. All KINSOL settings are defaults.

| Preconditioner | Newton iterations | Krylov iterations |
|---|---|---|
| Network | 13 | 208 |
| Block-Jacobi | 16 | 785 |
| Network, msbset = 1 (diagnostic) | 12 | 12 |

With msbset = 1 the preconditioner is exact, so GMRES needs about one iteration per Newton step.

PTC from the start: with the shift included in the factorization, 23 Krylov iterations; with the shift dropped, 44.

`across_solves` over 5 slabs with a drifting solution: 1 reassembly + 4 reuses (21 Newton, 55 Krylov), against 5 reassemblies with `every_setup` (13 Newton, 19 Krylov). Reuse trades assembly cost for iterations.

## Caveats

- The blocks must be assembled. Unlike matrix-free block-Jacobi, the Schur complements are dense per element.
- The solve is exact only for the frozen Jacobian.
- The sweep along a pipe is sequential.
- `NetworkSolver` stores the line factors in the `BlockLine` objects of the matrix it was given.
- The conditioning study uses the N = 0 (finite-volume) member of the DG line structure. The rank structure, not the element interior, determines the cost model.
