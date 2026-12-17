# 0017. Solver scaling: SI unknowns, per-slab scaling at the solver boundary

Status: Accepted

Source: PLAN.md D17, issue #76

## Context

Under ADR 0016 the KINSOL tolerances are fixed, so the scaling vectors decide what "converged" means: the absolute tolerance on residual row i is uround^(1/3)/f_scale_i. KINSOL uses the scaling in its stopping test, initial-guess test, linear tolerance, line search, step test, finite-difference Jv increment and the pseudo-transient (PTC) mass matrix. The exact Newton iterates and the root do not depend on it.

The draft D17 proposed nondimensional unknowns with acoustic reference scales (ρ0, ρ0c0, ρ0c0²). The independent assessment in issue #76 showed, with a backward-Euler finite-volume prototype of quasi-1D Euler in water at 15.5 MPa and KINSOL's stopping logic emulated from the pinned 7.9.0 source:

- Acoustic scaling is right for the unknowns: it fixes conditioning at fixed acoustic CFL (theory chapter T7), pivoting, the step test and the finite-difference increment.
- Acoustic scaling is wrong for the residual. With inexact linear solves the default tolerance permits pressure errors of 0.35 to 2400 ρu² at Mach 1e-3 to 1e-4.
- At M = 1e-4 with short slabs, the acoustically scaled residual of the previous state passes KINSOL's initial-guess test. KINSOL returned without iterating in 54 of 100 slabs and the pressure error reached 59 ρu².
- Fixed convective or Mach-scaled references need a reference velocity, which is zero at rest. Scales taken from the initial state go stale in a blowdown.

## Decision

- **SI everywhere**: I/O, data, EOS, kernels and solver unknowns. No dimensionless unknowns are stored and the pressure is not split.
- **Scaling is two diagonal vectors at the solver boundary**, recomputed for every slab from that slab's own state, residual and Jacobian.
- **`u_scale = 1/U`.** U is the magnitude of each unknown from the slab-start state: Aα_kρ_k·(1, c_k, c_k²) for the mass, momentum and energy of phase k (the magnitudes of the acoustic eigenvector, nonzero at rest); for other unknowns (power, precursors, temperatures) their own magnitude.
- **`f_scale = 1/S`, with S = max(B, 100·γ_n·T/u^(1/3))** per component and field:
  - B is the largest absolute residual of the canonical predictor (slab-start state held constant in time, with the new slab's boundary data), per component and field;
  - T = |J|·U, the row sums of the absolute Jacobian times U, which is the size of the terms that make up each residual row;
  - γ_n = n·u/(1 − n·u) is the round-off bound of one residual entry, with n the operation count declared by the residual kernel and u the unit round-off;
  - 100 is the inverse of KINSOL's 0.01 initial-guess factor, so that a residual at round-off level passes the initial-guess test.
- **KINSOL tolerances stay at their defaults** (ADR 0016). No reference Mach number, velocity, pressure or length enters.
- The preconditioner equilibrates internally with (T, U).
- The PTC mass matrix is diag(T/U), which is dimensionless and of the order of the CFL number, not diag(u_scale/f_scale), which would inherit B.
- `KIN_STEP_LT_STPTOL` after a full Newton step with a current Jacobian is reported with its own status, not as a stall. That status is not a converged state (ADR 0024). Returns at the initial guess are counted in the solver statistics.

## Alternatives considered

- **Nondimensional unknowns with acoustic reference scales** (draft D17): rejected for the residual, see Context. Kept as `u_scale`.
- **Convective or Mach-scaled residual scales**: need a reference velocity, which is zero at rest and in a hydrostatic start; a floor would be a hand-picked number.
- **Scales from the initial state**: stale in a blowdown (15.5 MPa to 0.1 MPa, 700 to about 1 kg/m³).
- **Pressure split** (reference plus perturbation): the pressure is not an unknown, double precision gives the pressure to 1e-8 ρu² at M = 1e-4, and subtracting a reference pressure in the flux gains nothing because the round-off comes from evaluating p(ρ, e). B replaces the split for the scaling.
- **Tighter hand-picked tolerances**: excluded by ADR 0016.

## Consequences

- With the default tolerances the residual of a transient slab is reduced to u^(1/3) of the predictor residual. A steady or nearly steady slab is accepted at about a hundred times round-off, so an exact steady state is accepted at iteration 0 (gate WB-1).
- Worst-case dynamic-pressure error permitted by the default test: 3e-5 to 1.4e-2 ρu² at Mach 1e-3 to 1e-4, against 0.35 to 2400 for acoustic scaling.
- Documented limit: the dynamic pressure is certified down to M ≈ 1e-4. Below that the default pair cannot certify it; this is a property of ADR 0016 with conservative unknowns.
- Physics kernels provide a `magnitude(state)` function and declare an operation count n per residual kernel. The L1-E scaling layer computes T and B per slab. The KINSOL wrapper fills the vectors through the `scaling` hook, has a separate PTC mass vector, a distinct status for a step-tolerance stop after a full Newton step, and counts initial-guess returns.
- New verification gate LM-3 (slow ramp at M = 1e-4: no slab is accepted at iteration 0 unless it is an exact steady state). LM-1 runs with real KINSOL.
- Theory chapter T7 states its conditioning result "at fixed acoustic CFL" and restricts its scaling recommendation to `u_scale` and the preconditioner.
- Row and column scaling do not change the root or discrete conservation at the root; at a finite tolerance the mass defect per slab is bounded by the tolerance.
