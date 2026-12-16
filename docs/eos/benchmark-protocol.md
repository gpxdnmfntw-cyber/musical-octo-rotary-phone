# EOS benchmark protocol (L2-BM)

Status: fixed before any candidate (L2-B/L2-C) result exists (tracking #51, issue #53, lead ruling 4 on PR #20). Stand-in runs of the harness (IF97, stiffened gas) were made while writing the harness; the amendments below record the changes made after those runs and before any candidate existed.
Changes to this protocol after the first candidate run must be recorded here with a date and reason,
and the affected results must be rerun.

## 1. Purpose and neutrality

The harness compares EOS implementations that satisfy the L1-A concept `stdg::euler::Eos`
(`include/stdg/euler/eos.hpp`, branch `claude/l1-euler-kernels`): `pressure(rho, e)` returning
`eos_point` (p, p_rho, p_e, p_rhorho, p_rhoe, p_ee), and `internal_energy(rho, p)`.

Candidates in this benchmark: L2-B candidate (A) s(rho, e) and L2-C candidate (B) f(rho, T).
Until they land, the stand-ins are:

- the IAPWS-IF97 reference (`stdg::eos::if97`, offline, iterative inverse), and
- stiffened gas (`stdg::euler::stiffened_gas`, parameters in section 2.3).

The protocol does not assume a winner. Both candidates get the same states, the same accuracy
targets, the same solver settings, the same seeds and the same timing method. The decision rule
is in section 7 and is applied mechanically by the report script.

## 2. Inputs

### 2.1 State sets (identical for all candidates)

States are generated once from the IF97 reference at (p, T). Each entry stores its IF97 region tag
(the region is needed by the reference adapter, section 2.2). The candidate under test receives the
pair (rho, e) of the IF97 state and must return p, T, c^2 and derivatives there.

| set | definition (IF97 (p, T)) | purpose |
|---|---|---|
| liquid | p = 10 MPa, T = 300, 450, 600 K | single-phase liquid, region 1 |
| liquid_low_T | p = 0.5 MPa, T = 275.16 K (lower end of the liquid range, >= 273.16 K) | low-temperature lower bound of L2 domain |
| vapour | p = 1 MPa, T = 500 K; p = 5 MPa, T = 600 K | region 2 |
| near_saturation | p = 5 MPa, T = Tsat(p) - 0.5 K (liquid), and Tsat(p) + 0.5 K (vapour), with Tsat from IF97 | saturation neighbourhood |
| near_critical | region 3, (rho, T) = (322 kg/m^3, 647.0 K) and (250, 647.5 K) | critical neighbourhood |
| overpressure | region 3, p = 18 MPa and 21 MPa at T = 620 K and 640 K | surrogate domain to 21 MPa (lead ruling 5) |
| metastable | superheated liquid p = 0.1 MPa, T = 400 K; metastable vapour p = 0.5 MPa, T = 420 K | metastable branches |

The state set is fixed in `benchmarks/eos/bench_eos.cpp` (`build_states`) and printed by
`bench_eos --dump-states`. Each listed (p, T) pair is kept only if IF97 evaluates it; the liquid
set keeps T below Tsat(p) - 1 K and the vapour set T above Tsat(p) + 1 K. The set has 59 states
(liquid 24, vapour 8, near-saturation 6, near-critical 12, overpressure 6, metastable 3).

*Amendment 1 (recorded after the harness stand-in runs, before any candidate (L2-B/L2-C) result existed).*
The state set was first described with a uniform grid and a separate generator tool. The
generator is the harness itself (`--dump-states`), and the set is the explicit list above.
The count is 59, not "at least 50 uniform"; the explicit list covers the sets of this section.

### 2.2 Reference values and derivatives

- Reference p, T and c^2 at each state come from the IF97 reference via `evaluate_pT` and
  `evaluate_rho_e` (with the state's region tag as the equation).
- Reference first partials p_rho and p_e are analytic in (rho, e) from the IF97 (rho, T)
  properties (dp/drho and dp/dT at constant T, and c_v). Reference second partials p_rhorho,
  p_rhoe, p_ee are central differences of those first partials, with a relative step of 1e-4,
  combined with Richardson extrapolation (one extra level, step 0.5e-4). The report prints the
  reference's estimated error (the Richardson level difference) as `ref_err`.
- The IF97 reference's own (rho, e) to T inversion has a tolerance of about 1e-5 relative in
  T. Consistency checks that difference the reference (section 6) can therefore show noise at
  that level; this is reported as reference noise and is not a candidate failure.

*Amendment 2 (recorded after the harness stand-in runs, before any candidate (L2-B/L2-C) result existed).* The first-partial formulas use
the (rho, T) properties dpdrho_T, dpdT_rho and cv as stated above, not finite differences of the
reference. The earlier wording "finite differences of the reference pressure" is withdrawn.
- Stiffened gas partials are exact (closed form, section 2.3), so they serve as a check of the
  reference machinery (section 6).

### 2.3 Stand-in EOS parameters

- Stiffened gas: gamma = 4.4, p_inf = 6.0e8 Pa, q = 0 (the L1-A default values), applied at the
  states of section 2.1 with (rho, e) taken from the same IF97 states. Stiffened gas is not
  expected to reproduce IF97; its accuracy column is reported as it is, not as a pass/fail gate
  for the candidate comparison.

## 3. Measured quantities

### 3.1 Pointwise evaluation cost (P)

For each candidate and each state, the harness measures, in nanoseconds per evaluation:

- P_p: p only,
- P_T: temperature (for candidates that provide it; otherwise the reference evaluation),
- P_c2: c^2 (with p, p_rho, p_e),
- P_full: the full derivative set (p, p_rho, p_e, p_rhorho, p_rhoe, p_ee, and the thermo factors
  c^2, kappa, eps from `stdg::euler::thermo`).

Each timed block runs a fixed number of repetitions K (chosen so that one block takes at least
20 ms), with 3 warm-up blocks, and reports the median and interquartile range over 15 blocks.
Timing uses `std::chrono::steady_clock`. The result sink discards values via a volatile write so
that the compiler cannot remove the evaluation.

### 3.2 Accuracy (A)

On the same states, relative errors against the reference:

- e_p = |p - p_ref| / max(|p_ref|, 1 kPa),
- e_T = |T - T_ref| / T_ref (only for candidates that provide T),
- e_c2 = |c2 - c2_ref| / c2_ref,
- e_d = max over {p_rho, p_e} of |x - x_ref| / max(|x_ref|, scale), where scale is the median
  magnitude of that quantity over the set (guards against zero crossings),
- e_dd = the same for {p_rhorho, p_rhoe, p_ee}.

Each set reports the max and the 95th percentile. Accuracy is reported for every state set
separately and for all sets together.

### 3.3 Nonlinear solve (S)

Problems (fixed; generated by the harness, not by the candidate):

- **P1 pressure equilibrium**, N cells (N in {8, 32}): unknowns (e_1..e_N, P), residuals
  F_i = p(rho_i, e_i) - P for i = 1..N, and F_{N+1} = sum_i rho_i e_i V_i - E_tot. Densities
  rho_i and volumes V_i = 1/N are fixed by the case (see Amendment 3); E_tot is the total energy
  of the nominal state. Unknown count: N+1.
- **P2 Euler slab, implicit Euler step** (N cells in {16, 64}, wall boundaries, Rusanov flux,
  fixed dt and dx; see Amendment 3): unknowns U_i = (rho_i, m_i, E_i) per cell, residual
  R_i = (U_i - U_i^n) / dt + (F_{i+1/2} - F_{i-1/2}) / dx. The pressure in the flux is
  p(rho, e) with e = E/rho - u^2/2. Unknown count 3N.

*Amendment 3 (problem definition, recorded after the stand-in runs, before any candidate result existed).* Both problems
are nondimensionalized by fixed reference scales (part of the problem, identical for all
candidates, not solver tolerances): P1 uses e/E_REF with E_REF = 1e5 J/kg, P/P_REF with
P_REF = 1e6 Pa, and the energy row divided by ETOT_REF = 1e8. P2 uses rho/1e3, m/1e5, E/1e8 with
the time step dt = 1e-5 s and the domain length 1 m (N cells, dx = 1/N, Rusanov flux, mirrored
ghost cells with reversed momentum at both walls). The nominal states are rho_i = 950(1 + 0.02
cos th_i), p_i = 1e6(1 + 0.1 sin th_i), th_i = 2 pi i / N, and u_i = 0.1 sin th_i (P2 only). The
energies come from the candidate's own inverse e(rho, p), so every candidate starts from the
same physical state. P1: unknowns (e_i/E_REF, P/P_REF). Seeded perturbations: relative 0.5 for
e, relative 0.2 for P and rho/E (P2), and absolute 0.05 (scaled units) for momentum (P2).

Each problem is solved with `stdg::solver::KinsolSolver` using `KinsolOptions{}` defaults
(line-search Newton, SPGMR, default tolerances `fnorm_tol = 0` and `scaled_step_tol = 0`,
no PTC, no block preconditioner, no unit scaling hooks, library default `max_iterations`).
No tolerance, gate or scaling is hand-picked per candidate (D16).

Two Jv variants:

- **FD**: no `jac_times_vec` (KINSOL's difference quotient),
- **AN**: analytic `jac_times_vec`: for P1 the exact product from the eos_point partials; for P2
  the directional derivative computed by forward-mode `stdg::euler::dual<1>` seeded with v.

Metrics per (problem, N, Jv variant, initial guess): KINSOL flag and `SolveStatus`, nonlinear
iterations, residual evaluations, linear iterations, Jv evaluations, preconditioner setups,
wall time (median over 10 repetitions with a warm-up), and final ||F||_inf.

Initial guesses: for each problem one nominal guess, plus 200 perturbed guesses generated by a
fixed seed (`std::mt19937_64` with seed 20260516) with the perturbations of Amendment 3. The
same sequence is used for every candidate and both Jv variants.

*Amendment 4 (cost, recorded after the stand-in runs, before any candidate result existed).* One IF97 reference
evaluation of p(rho, e) costs about 3 ms (it solves for T), so the IF97 stand-in runs only the
smallest sizes (P1 N = 8, P2 N = 16) and 20 seeds (not 200). Candidates run every size and 200
seeds. The IF97 stand-in's robustness numbers are therefore for reference only.

### 3.4 Jacobian conditioning (J)

At the nominal initial guess and at the converged solution (if any), the dense Jacobian is
assembled from the analytic Jv columns (unit vectors), factorized with `stdg::solver::lu_factor`,
and the reciprocal 1-norm condition estimate is taken from `stdg::solver::lu_rcond_estimate`.
Both candidates use the same procedure; the Jacobian of each candidate is its own.

### 3.5 Cost per residual plus Jacobian (C)

C = median time of one residual evaluation plus one analytic Jv product, over the nominal solve
state set (all cells). Reported in microseconds per call together with the dense assembly time
for the Jacobian (section 3.4).

### 3.6 Warm-start memory and history (W), only where a candidate uses warm starts

For a candidate that needs a warm start (for example the T(rho, e) inversion of candidate B), W
reports:

- bytes of warm-start storage per point (the candidate declares it through the
  `warm_start_bytes_per_point` member; 0 if it declares none), times the number of points in a
  solve,
- cost of the same state sequence with a cold start versus a warm start (ns per evaluation),
- the largest change in the output (p, T) between a warm-started and a cold-started evaluation of
  the same state, to show that the history does not change the answer beyond the accuracy target.

A candidate without warm starts reports W = 0 bytes and the cost ratio 1.

## 4. Accuracy targets (equal achieved accuracy)

Two accuracy targets are fixed: tau_loose = 1e-4 and tau_tight = 1e-6, applied to the 95th
percentile of e_p, e_c2 and e_d over all state sets (the max is also reported).

A candidate with an accuracy knob (for example the Chebyshev degree of its surrogate) is run over
its knob range; the cost at each target is taken at the smallest knob value that meets the target
on all states. A candidate with no knob (the IF97 reference, stiffened gas) is reported at its own
accuracy and marked "fixed". Comparison of two candidates is made only at a target both reach.
If one does not reach a target, that target is reported as "not reached" for that candidate.

## 5. Symmetric robustness

The robustness set is the same for every candidate: P1 and P2 with the 200 seeded initial guesses
of section 3.3, for each Jv variant. The robustness rate is the fraction of solves with
`SolveStatus::converged`. Evaluations that return an invalid or out-of-table status (the in_table /
extended / invalid status of candidate A and B, or the stiffened and IF97 equivalents) count as
failures when the solver stops on them; the number of such evaluations is reported.

Gate: a candidate passes the robustness gate for a problem if its rate is at least 0.99 for FD and
AN separately. A candidate failing the gate is reported as failing, and its other metrics are
still reported.

## 6. Harness self-checks (run before any candidate)

These checks run on the stiffened gas and reference paths only, and must pass before the report is
produced:

1. the first partials p_rho and p_e agree with central differences of p(rho, e) to 1e-7
   relative (run on every candidate; the threshold is reported with the value; the threshold is
   1e-7, not the 1e-8 first written, because the central difference at step 1e-6 has round-off
   near 1e-9 to 1e-8 on these magnitudes, recorded as Amendment 5),
2. the reference Richardson estimate (`ref_err`) is below 1e-4 on the states of section 2.1
   (reported, not a gate),
3. *(replaced; Amendment 5)* the nominal solves of P1 and P2 report their status; a stand-in
   that does not converge on the nominal guess is reported as such,
4. the analytic (AN) Jv agrees with a forward difference of the real residual to 1e-6 relative
   on P2 N = 16 (the threshold is reported with the value).

*Amendment 5 (recorded after the harness stand-in runs, before any candidate (L2-B/L2-C) result existed).* The manufactured-solution residual
check of item 3 was not implemented: P1 and P2 have no simple manufactured solution that is
independent of the EOS. Item 3 is replaced by the nominal solve status reported in the solve
table.

## 7. Decision rule

Applied per problem class (P1, P2) and per Jv variant, in this order:

1. **Accuracy gate.** A candidate must reach tau_tight on its own state sets, or it is reported as
   not reaching tau_tight. Candidates are compared only at targets both reach.
2. **Robustness gate.** Rate at least 0.99 for both Jv variants (section 5).
3. **Solver effort.** At the common target, compare median nonlinear iterations, linear iterations
   and KINSOL failures. A difference of more than 10% in iterations or linear iterations, with
   the same failures, is a difference. Otherwise it is a tie.
4. **Conditioning.** Compare the median and worst rcond (section 3.4). A rcond that differs by more
   than a factor of 2 is a difference.
5. **Tie-break.** If the result is a tie in steps 3 and 4, the lower C (section 3.5) wins. If the
   wall time difference is within the IQR of both, the result is reported as a tie with no winner.

Warm-start cost (section 3.6) is reported for candidate B; it is not a gate and is shown next to
the result.

The report states the winner as the output of this rule and nothing else. No candidate is
labelled "expected" or "preferred" in the documentation or the report.

## 8. Reproducibility

- Build: `-DSTDG_WERROR=ON`, g++-13, RelWithDebInfo, `cmake --build ... -j2`.
- Each result file records: git commit, compiler, flags, CPU model (from `/proc/cpuinfo`),
  SUNDIALS tag, and the state-set and seed values.
- Commands: `cmake --build <build> --target bench_eos -j2`, then
  `<build>/benchmarks/eos/bench_eos > results.jsonl` (options `--seeds N`, `--if97-seeds N`),
  then `python3 -I benchmarks/eos/report.py results.jsonl > report.md`.
- The harness is built only when `include/stdg/euler/eos.hpp` (L1-A) and `stdg::solver` (KINSOL)
  are present in the tree (`benchmarks/eos/CMakeLists.txt`). Until L1-A is merged, the target is
  not built by CI; it has been built and run locally against the L1-A headers.
- Results are written as JSON lines by the harness, and `benchmarks/eos/report.py` turns them into
  a markdown report. The report script runs with `python3 -I`.
- Timings are on a shared machine; the IQR is reported with every median, and comparisons use the
  section 7 rule rather than single numbers.

## 8a. Open amendments

*Open amendment 6 (pending decision D17; not applied).* The P1 formulation (section 3.3, Amendment 3)
has a low Jacobian reciprocal condition number (rcond about 1e-5 for the stiffened-gas stand-in).
The cause is the scale of the energy-constraint row against the pressure rows. Any change to the
P1 scaling will be made only after the D17 scaling decision is taken, and will be recorded here
with its date and reason before any candidate comparison is run. Until then P1 rcond values are
reported as measured under the current formulation.

*Interface note.* Since the L1-A merge, `eos_point` carries `eos_status` (in_table, extended,
invalid). The harness sets `invalid` on a failed reference evaluation. The second partials enter
the residual through m_F = 2 (see the L1-A concept header). No candidate comparison has been run.

## 9. Not in scope

- Two-phase mixture EOS and the Maxwell-Stefan (Dalton) diffusion term (T2), except through the
  candidates' own accuracy on the saturation states.
- Chebyshev surrogate fitting cost (L2-A).
- Full Euler slab (L1 driver) and the space-time DG solve; the P2 problem is a single-step
  stand-in.
