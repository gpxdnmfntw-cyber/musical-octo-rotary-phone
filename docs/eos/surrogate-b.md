# Runtime EOS, candidate (B): Helmholtz surrogate f(ρ, T)

Work package L2-C (issue #54, tracking #51). Code: `include/stdg/eos/surrogate_b/`,
`include/stdg/cheb/jets.hpp`. Tests: `tests/surrogate_b/test_surrogate_b_*.cpp`,
`tests/surrogate_b/bench_surrogate_b.cpp`, `tests/cheb/test_cheb_jets.cpp`.
Specification: T3 chapter (`docs/theory/T3-if97-surrogates.md`) §4, §8–§12 and the lead
rulings on PR #20; EOS concept of L1-A (`include/stdg/euler/eos.hpp`, final version on issue #51);
admissibility and status semantics: ADR 0019 (`docs/decisions/0019-admissibility.md`).

## 1. What is implemented

| Header | Content |
|---|---|
| `cheb/jets.hpp` | `stdg::cheb::basis_jets`: T_n and its derivatives up to a given order, generic scalar; degree-based like `basis_values<N>`: fixed-degree form `basis_jets<N, Order>(x)` and a span form with size check; the unchecked pointer kernel is `detail::basis_jets_kernel` |
| `surrogate_b/table.hpp` | data layout (`patch`, `phase_table`, T3 §12.2) and evaluation of f(ρ,T) with all partials up to order 3: patch map with shear in either coordinate, ln ρ or ρ, carried `T ln ρ` term, continuation on declared intervals (T3 D10.1), blend along one coordinate (T3 D9.4) |
| `surrogate_b/thermo.hpp` | p, e, s, g, c_v, c² and derivatives in (ρ,T) (T3 D4.1); transformation to (ρ,e) by the implicit function theorem (T3 P4.2), including the second partials of p and T |
| `surrogate_b/inversion.hpp` | scalar root solve with exact stopping conditions |
| `surrogate_b/line.hpp` | number of solutions of g(T) = target along a line of constant ρ, counted exactly from signs along the monotone pieces (uniqueness of T(ρ,e) and T(ρ,p), §2) |
| `surrogate_b/eos.hpp` | `helmholtz_eos`: option (i) `eval(ρ, e [, T_start])`, option (ii) `natural(ρ, T)` + `energy_constraint`, batched overloads, `pressure` / `internal_energy` of the L1-A concept, `inverse_pressure(ρ, p)` with all solutions |
| `surrogate_b/euler_adapter.hpp` | adapters to `stdg::euler::Eos`: `euler_eos` (stateless; the KINSOL path) and `euler_eos_warm` (one object per evaluation point; starts from the temperature of the last *committed* state, changed only by `commit()`); both declare `warm_start_bytes_per_point` and `temperature(ρ, e)` for the L2-BM harness (`docs/eos/benchmark-protocol.md` §3.6) |

**D15.** Table data are Chebyshev coefficients only (potential, band curves, blend weight).
They are evaluated through `stdg::cheb` and only at arguments in [-1, 1]: outside a patch the
reference coordinate is clamped and the continuation is built from the derivatives of the
series at the clamped point. This is the same C³ function as the stored edge and corner
pieces of T3 D10.1, which are linear images of the same coefficients; when the L2-A table
carries those pieces, either form can be evaluated. The truncated power-series algebra in
`jet.hpp` is a pointwise chain-rule device, not a representation.

**Status (T3 D10.4, ADR 0019).** One status type for `stdg::eos` and `stdg::euler`:
`surrogate_b::status` is an alias of `stdg::euler::eos_status` (values 0, 1, 2; "worst of" is
the maximum). `in_table` (admissible): all reference coordinates of the active patches in
[-1, 1]. `extended` (admissible, reported): a coordinate in a declared extension interval.
`invalid` (inadmissible): beyond a declared interval, band half-width ≤ 0, ρ ≤ 0, T ≤ 0,
c² ≤ 0, a non-finite result; for the inverses also no solution, or no *unique* solution, on
the declared set, and c_v ≤ 0 at the solution of e_B(ρ,T) = e (no local inverse). All outputs
of an invalid evaluation are NaN. The sign of p is no condition: p ≤ 0 is admissible wherever
the EOS is valid (ADR 0019 §1); negative pressures of the liquid table are returned
`in_table` / `extended`. Loss of thermodynamic stability (c_v ≤ 0 or (∂p/∂ρ)_T ≤ 0) at a
state that is not invalid is the reported indicator of ADR 0019, field `stability_lost`:
`natural(ρ, T)` returns a non-concave state with its geometric status and the indicator set,
not `invalid`. The conditions are geometry and exact signs; nothing is clipped and there is
no margin.

**Scalar types.** `eval` and `natural` are templates on the scalar: `real`, first-order dual
numbers (the type needs only arithmetic with itself and `real`, and `value()`; no
transcendental functions), and `std::complex` for complex-step tests. For a non-real scalar
the inner solve runs on the real values and one Newton step in the scalar's arithmetic
carries the first-order part to T.

**Table format.** The structs in `table.hpp` mirror T3 §12.2 field by field;
`from_table.hpp` fills them from the L2-A format (last section). The test
tables are fitted to the IF97 reference at start-up (`tests/surrogate_b/surrogate_b_test_tables.hpp`):
a two-patch liquid chain (region 1, blend in T), a vapour patch (eq. 15, sheared in T, ideal
part carried) and a region-3 patch (linear ρ, `n₁ R T ln ρ` carried), each with the smallest
degree of a ladder that meets the T3 §7 tolerances stored in the table header.

## 2. Finding T: the two options

The conserved variables give (ρ, e); the potential needs T with e_B(ρ,T) = e.

### Option (i): inner solve per evaluation

`φ(T) = e_B(ρ,T) − e`, `φ' = c_v > 0`. Newton, safeguarded by the bracket that the signs of φ
provide. Outputs and derivatives follow from P4.2 at the returned T; the iteration is never
differentiated.

**Stopping conditions (D16: no tolerance).** Each is an exact floating-point event:

* (a) φ = 0;
* (b) the Newton iterate equals the current one (step below the spacing of T);
* (c) the bracket has collapsed to neighbouring floating-point numbers.

A Newton step that does not strictly decrease |φ| never ends the solve. Far from the root
an overshoot to the opposite side does that; it is followed, since it shrinks the bracket. A
step on the same side that does not decrease |φ| is impossible for an increasing function in
exact arithmetic: it happens at the round-off floor, and where φ is not increasing between the
two points (c_v ≤ 0 on an extension). In both cases the solve looks for a bracket (opposite
sign at T + 2ᵏ·step, k = 1, 2, …, and by bisection towards the edge of the declared set if a
probe cannot be evaluated) and shrinks it to (a)–(c). An accepted iterate with c_v ≤ 0 and no
bracket yet probes the same way, in the direction where an increasing φ has its root. The
value returned is the evaluated T with the smallest |φ|. An iterate that is `invalid` halves
the step until it can be evaluated or the halved step vanishes in floating point (then: no
solution in that direction, `invalid`). The number of halvings and of iterations is not
capped by a chosen constant; termination follows from strict decrease of |φ| or strict
shrinking of the bracket.

*Earlier versions* (review of PR #83, B1) stopped at a non-decreasing step: `stagnation_rule::
plain` at the first one on either side, the default at a same-side one once a sign change was
found anywhere. Where φ is not increasing between the points, or after an ordinary overshoot,
that returned points that are not roots with a valid status (vapour ρ = 13.4230 kg/m³: 574.26 K
instead of 445.37 K). The `plain` rule is removed, and the stagnation stop with it; its saving
(0.15–0.7 evaluations per solve) was measured with that defect.

**Uniqueness of T(ρ, e).** e_B(ρ, ·) is increasing where c_v > 0. On the in_table set the
tables are fits to IF97 within T3 §7 (c_v to 10⁻⁴ relative, IF97 c_v > 0). In a band blended in
T on an extension, the blend −T(W″ Δf + 2W′ Δf_T) of the inter-patch difference Δf can make
c_v < 0: production liquid table, L1b/R3L band, 611.2–613.7 K at 750–756 kg/m³ (p ≈ 75 MPa,
`extended`). There e_B = e has three solutions for e in a range of ~540 J/kg, two with c_v > 0;
a warm start could pick either (review B3: 610.197 K / 72.05 MPa from the stateless start,
614.608 K / 78.21 MPa from 614 K). Therefore a solution found in a T-blend band at an
`extended` state is checked: the solutions of e_B(ρ, ·) = e on the band are counted
(`line.hpp`). Between consecutive nodes (CGL nodes of the band, as many as the largest number
of terms of the two patches plus the weight degree) every zero of c_v is located by an
exact-event solve on c_v (derivative c_v′ from the order-3 jet), and so is every interior
minimum of |c_v| that the sign of c_v′ shows, to see whether c_v changes sign there; e_B is
monotone between the resulting points, and the count follows from the signs of e_B − e at
them. More than one solution: `invalid`, `stability_lost` set, whatever the start; so the
stateless and every warm start give the same status, and where the solution is unique the
same T to round-off. Outside the bands e_B(ρ, ·) is one patch and its monotonicity on the
declared set is a table property (no c_v ≤ 0 found on the production table in a scan of all
declared states; a build-time gate belongs to the producer, PR #72). The only assumption of
the count is resolution: at most one zero of c_v, or one extremum of c_v, between consecutive
nodes; `test_surrogate_b_table_file` compares it with a dense 0.002 K scan around the fold
(13 566 energies at 41 densities: 203 with several solutions, 0 mismatches) and
`test_surrogate_b_inversion` on a test table with a fold built in. Cost: 60–75 potential
evaluations for such a state, instead of ~6; in_table states and states outside the bands do
not pay it.

**Start value.** Stateless: from the band curves of each patch whose band contains ρ (centre
of the band at this ρ; for a patch sheared in density a bisection on the stored centre line
that ends on the geometric condition "inside the band"). Among the candidates with c_v > 0 the
one with the smallest |φ| starts the solve; all enter the bracket. If the solve from them
fails, starts in the declared u-extension of each patch (inner end, middle or outer end of
the extension interval where ρ lies in the continued band) are tried: along a line of
constant ρ the declared set need not be connected (review of PR #83: ρ = 969.35 kg/m³ at
250 K, −33 MPa, reachable only through the u-extension of L1a, was `invalid`; now `extended`
with T to 10⁻⁹). Warm: a caller-supplied T (falls back to the stateless start if that T is
invalid or the solve from it fails; a non-unique result is returned as such).

**Inverse in (ρ, p)** (`inverse_pressure`, `internal_energy`; initial and boundary data). The
solutions of p_B(ρ, T) = p are counted along the whole declared line at ρ by the same method
(nodes from each patch's temperature range, extensions included, and the band edges), each is
solved on its monotone piece and returned with its status. Selected: the only solution, or
the only `in_table` one; otherwise invalid. Near the density maximum of liquid water
((∂p/∂T)_ρ changes sign) there are two in_table solutions, e.g. 0.1 MPa and 273.5 K: 273.500 K
and 280.872 K (review B2); the result is then invalid (`internal_energy` NaN), both are listed,
and the caller has to supply T. Near ambient conditions the liquid line has a second
solution on the supercooled extension below 273.16 K, which is `extended` and not selected.
Cost: 90–150 potential evaluations per call.

### Option (ii): T as an additional unknown

`natural(ρ, T)` returns p, e_B, s, g, c_v, c² and their derivatives in (ρ,T) in one
evaluation; `energy_constraint` gives r = e − e_B(ρ,T) with ∂r/∂ρ = −(∂e_B/∂ρ)_T, ∂r/∂e = 1,
∂r/∂T = −c_v. Eliminating T with these partials reproduces the (ρ,e) derivatives of option (i)
to round-off (test `constraint_form_matches_inner_solve`).

**Consequences for the residual layout (L1-B, #46; L1-E, #44).**

1. *Unknowns.* One more Chebyshev series per water phase and element (the coefficients of
   T, same space-time degree). For single-phase Euler the block size per node grows from 3 to
   4; for the n-phase model by one per phase that uses a table.
2. *Constraint rows and padding.* Nonlinear terms are evaluated at padded nodes (M ≥ 2N+1 in
   time) and projected. With T a degree-N series, the constraint can only be imposed in
   projected form, Π_N[e_h − e_B(ρ_h, T_h)] = 0. At the padded nodes e_B(ρ_h, T_h) ≠ e_h
   then, so the pressure used in the fluxes is not p(ρ_h, e_h): option (ii) is a *different
   discretisation* (T_h polynomial) from option (i) (T a non-polynomial function of ρ_h,
   e_h). The difference is of the order of the projection error, and the discrete energy is
   no longer tied to the pressure pointwise. This needs its own entropy/consistency analysis
   in T1/T2 before it can be adopted.
3. *Scaling.* D16 requires the residual scaling to come from the discretisation. The
   constraint rows have units J/kg and need a scale of their own (a natural one is c_v·T or
   c² of the reference state); the unknown T needs an unknown scale. Both are new inputs to
   the KINSOL wrapper.
4. *Jacobian and preconditioner.* The constraint block ∂r/∂T = −c_v is diagonal at the nodes
   and non-singular where the state is admissible, so T can be eliminated node-wise (static
   condensation) — which gives back the Jacobian of option (i). A preconditioner that does
   not condense sees a saddle-type block; the L1-E line solve and junction Schur complement
   would have to carry the fourth field or condense first.
5. *Interfaces.* Traces, boundary data and junction states need T as well (or a one-off
   solve at the boundary), and initial data must provide a consistent T.
6. *Admissibility.* T > 0 becomes a KINSOL inequality constraint on an unknown (lead ruling 8
   notes constraints act on unknowns only) — for nodal values; for coefficients of a series
   it is not directly expressible.

Option (ii) is Newton's method on the coupled system; option (i) is the same system with T
eliminated exactly at every residual evaluation.

## 3. Measurements

Machine of the development container, g++-13, RelWithDebInfo; processor time, smallest of
several repetitions over 4000 `in_table` states per table with generic energies (not exact images
of representable temperatures). `tests/surrogate_b/bench_surrogate_b.cpp` prints all of this.
The machine is shared: timings vary by tens of percent between runs; evaluation counts are
deterministic. Test tables first, the production table after.

**Kernel cost** (one potential evaluation, test tables):

| Table (terms) | e_B, c_v only (order 2) | all outputs and derivatives (order 3) = option (ii) |
|---|---|---|
| liquid (9 × 9, two patches) | 0.59–0.66 µs | 1.7–1.9 µs |
| vapour (17 × 17) | 0.80–0.98 µs | 2.1–2.4 µs |
| region 3 (13 × 9) | 0.57–0.87 µs | 1.7–2.7 µs |

**Option (i), mean inner evaluations (start samples included) and cost relative to (ii), test
tables:**

| Start | liquid | vapour | region 3 |
|---|---|---|---|
| stateless | 5.88 (3.9×) | 6.31 (4.0×) | 5.81 (3.6×) |
| warm, start error ≈ 10⁻⁷ K | 3.60 (3.0×) | 4.13 (3.1×) | 3.81 (3.0×) |
| warm, 1 mK | 4.54 | 4.88 | 4.68 |
| warm, 0.1 K | 4.74 (3.3×) | 5.14 (3.5×) | 4.87 (3.3×) |
| warm, 1 K | 5.54 (3.6×) | 5.57 (3.5×) | 5.65 (3.3×) |
| warm, 5 K | 5.66 | 5.91 | 5.84 |

**Production table** (`data/eos/if97_surrogate_B.txt` of PR #72, degrees 12/20/12 and 28/20/8),
claimed-domain in_table states:

| | (ii) | stateless (i) | warm (i), start = previous solution |
|---|---|---|---|
| liquid, review of PR #83 (-O3, head 1e2b045) | 1.86 µs | 3.9× | 2.9× |
| vapour, review of PR #83 (-O3, head 1e2b045) | 2.42 µs | 4.7× | 3.5× |
| liquid, this revision (-O3) | 1.75 µs | 4.1× (6.92 evaluations) | 2.8× (4.03) |
| vapour, this revision (-O3) | 2.06 µs | 4.5× (7.24 evaluations) | 3.1× (3.93) |

Largest count observed (test tables): 11 or more evaluations in under 1 % of the stateless solves.
Removing the stagnation stop (§2, review B1) costs 0.05–0.2 evaluations per stateless solve
(before: 5.82 / 6.10 / 5.76).

Reading:

* The warm start saves 2.0–2.3 evaluations against the stateless start when the stored T
  is the previous solution, and little once the start error exceeds 1 K (the stateless start
  is typically within tens of kelvin and Newton is quadratic).
* Reaching the round-off floor by exact events costs 1.5–2 evaluations beyond the point
  where a 10⁻¹³ relative tolerance (T3 §4) would stop. From a start error of 10⁻⁷ K the
  solve needs 3.6–4.1 evaluations although one Newton step already reaches round-off.
* Stopping events, stateless: liquid φ = 0 29 %, step vanished 30 %, collapse 41 %; vapour
  71 % / 0 % / 29 %; region 3 39 % / 0 % / 61 %. In the vapour the round-off of e_B exceeds
  c_v times half the spacing of T, so (b) never occurs.
* Energy consistency: |e_B(ρ,T) − e| / |e| ≤ 2.8·10⁻¹⁵ (liquid), ≤ 6.1·10⁻¹⁶ (vapour, region 3).

**History dependence of the warm start** (`tests/surrogate_b/test_surrogate_b_inversion.cpp`, 12000 solves per
table from start errors ±10⁻⁶ … ±10 K, compared with the stateless result at the same
(ρ, e)):

| | liquid | vapour | region 3 |
|---|---|---|---|
| T bitwise equal to the stateless result | 87 % | 33 % | 59 % |
| largest difference in T (spacings of T) | 15 | 19 | 5 |
| mean difference (spacings) | 0.33 | 1.91 | 0.57 |
| largest |Δp| / (ρ c²) | 1.4·10⁻¹⁵ | 2.1·10⁻¹⁵ | 1.1·10⁻¹⁵ |

This holds where T(ρ, e) is unique, which the evaluator now guarantees for every result that
is not invalid (§2; the earlier claim "round-off level" without that check was false on the
L1b/R3L extension, review B3). Near the fold c_v is small and the same round-off of e_B gives
up to 10⁴ spacings (10⁻⁹ K; `uniqueness_in_the_liquid_blend_band`). So with a warm start F(u)
is not bitwise reproducible, and depends on the stored T at the level of 10⁻¹⁵ relative in the
pressure. That is round-off, not the 10⁻¹³ of a tolerance-based stop that T3 §11.2 note (i)
assumed when it estimated the noise seen by a difference-quotient Jv. The stateless evaluation
is bitwise reproducible (tested).

Memory and bookkeeping of the warm start: one real per padded evaluation node and table
phase, i.e. (2N+2)·n_s per element and phase per T3 §12.3, owned by the caller. The stored
value must come from accepted states only: a line-search trial or a Jv evaluation that
updated it would make F(u) at the same u depend on the trials evaluated before. Hence
`euler_eos_warm::pressure()` and `temperature()` never change the object; the caller calls
`commit(ρ, e)` (or `commit_temperature(T)`) after an accepted step, and the batched
`eval(ρ, e, T_start, out)` takes the start values as input only (tested: two different trial
sequences between the same commits give bitwise the same pressure).

**Model problem** (find (ρ, e) with p = p*, e + p/ρ = h*; Newton with exact Jacobian from a
neighbouring state; 400 problems per table):

| | Newton iterations (i) / (ii) | potential evaluations per problem (i) | (ii) |
|---|---|---|---|
| liquid | 2.91 / 2.90 | 14.3 order-2 + 3.9 order-3 | 3.9 order-3 |
| vapour | 2.64 / 2.86 | 13.5 order-2 + 3.6 order-3 | 3.9 order-3 |

Both formulations reach the same solution (agreement 10⁻¹²) in the same number of Newton
iterations; (ii) spends one potential evaluation per residual, (i) about 3.7 more order-2
evaluations per residual with the warm start. This is a 0-D collocation problem, where the
padding issue of §2 (ii) item 2 does not arise.

## 4. Choice

* **Default: option (i), stateless.** It keeps the residual layout of L1-B and the
  preconditioner of L1-E unchanged, makes F(u) a bitwise reproducible function of u, needs no
  memory, and satisfies the L1-A concept (one `pressure` call per state, a function of
  (ρ, e)). Cost on the production table: 4–5 times one natural-variable evaluation (review:
  3.9× liquid, 4.7× vapour; here 4.1× and 4.5×); 3.6–4.0× on the test tables.
* **Warm start: available, caller-owned, off by default.** It brings the cost to 2.8–3.5
  times one evaluation when the stored T is the previous accepted solution. Where T(ρ, e) is
  unique (every non-invalid result) its history effect is at round-off. It needs the commit
  hook after accepted steps and must not be updated by line-search trials; the stateless
  `euler_eos` is the adapter for the KINSOL path.
* **Option (ii): provided as an evaluator, not recommended for the slab now.** Per residual
  it is the cheapest (1×), and Newton iteration counts are equal on the model problem, but it
  changes the discretisation at padded nodes, the unknown and residual layout, the scaling,
  the preconditioner and the boundary interfaces. The benchmark (L2-BM) can use
  `natural` + `energy_constraint` to measure it at solver level if the lead wants that
  comparison; the warm-start metric W of the protocol is served by `euler_eos_warm`.

## 5. Open points

1. **Kernel speed.** The order-2 kernel at fixed ρ evaluates two-variable jets although only
   T-derivatives are needed; a one-variable variant (and, for patches sheared in T, a
   contraction over the density direction done once per solve) would reduce the inner cost.
   The final order-3 evaluation repeats the contraction of the last inner evaluation at the
   same T. Neither is done here; the numbers above are for the straightforward kernels.
2. **c_v > 0 on the declared set (PR #72).** The uniqueness check of §2 covers the T-blend
   bands; outside them monotonicity of e_B(ρ, ·) is a table property. A producer gate
   "c_v > 0 on the declared set" for blend bands with extensions and for single-patch
   extensions, analogous to the P10.3 gate for w_ext, would make it a checked one; the L1b/R3L
   fold of the current file would fail it.
3. **p ≤ 0.** Settled by ADR 0019 §1: p ≤ 0 is admissible wherever the EOS is valid. This
   evaluator conforms (negative liquid pressures down to p_lo are `in_table` / `extended`),
   and the status type is the shared one (§1).
4. **(p, T) entry point.** Near the density maximum e(ρ, p) is two-valued (§2); the natural
   entry point for initial and boundary data is (p, T) → ρ, which is not part of the concept.

## Table file of the fitting pipeline (L2-A, format v1)

`include/stdg/eos/surrogate_b/from_table.hpp` converts a phase of a loaded candidate (B) table
(`stdg::eos::table::table`, `docs/eos/table-format.md`) into the runtime layout `phase_table`:

| format | runtime |
|---|---|
| `dens log\|lin`, `shear d\|z`, `u_affine`, `curve a`, `curve w` | `patch::dens`, `shear`, `u0`, `hu`, `a`, `w` |
| `carried` (kappa) | `patch::carried` = kappa R |
| `piece 0 0` | `patch::c`, `nx`, `ny` |
| `dmax` | `patch::dmax_x`, `dmax_u` |
| `curve_ext`, the eight edge and corner pieces | not copied: `eval_patch` evaluates the same order-3 clamped expansions from the derivatives of the interior series at the clamped point |
| `band`, `phase ... z\|lnrho`, `weight` | `phase_table::bands`, `blend`, `weight` |
| `errors` of a patch | `patch_record` (kept next to the table) |
| `meta tolerances` | `phase_table::tol` (T3 §7 rows \|dT\|, \|dp\|/(ρc²), \|dc²\|/c², \|dc_v\|/c_v) |

The header is separate from `surrogate_b.hpp` because it needs the reader. Measured on
`data/eos/if97_surrogate_B.txt` (`tests/surrogate_b/test_surrogate_b_table_file.cpp`, built where
the reader and the file are present):

* all 100 conformance vectors of the file are reproduced, status included, with the criterion
  of the format (1e-10 of the largest magnitude of each partial); largest scaled deviation
  2.0e-11 (liquid), 1.7e-15 (vapour);
* against the reference evaluator of the reader at 24 000 random states of the squares
  enlarged by the declared lengths (interior, extension, beyond): same status everywhere,
  largest scaled deviation 6.1e-11 (liquid), 1.1e-14 (vapour). The liquid figure is the
  round-off of the two different evaluation orders of the extension with `dX = 4`;
* at given (rho, e) against IF97 in the pure zones of the declared domain every patch is
  within the T3 Sect. 7 tolerances and close to the accuracy record of the file (largest:
  dT 7.1e-5 K, dp/(rho c^2) 8.1e-7, dc^2/c^2 5.3e-5, dc_v/c_v 6.4e-5). The squares of the
  region-3 patches reach into the unstable region, where the evaluator returns `invalid`
  by the sign conditions; the comparison uses the domain the file declares;
* the stateless inner solve returns T within 66 spacings at the in-table conformance states,
  at most 0.45 of the conditioning bound 2δ/c_v + spacing (δ: round-off noise of e_B measured
  over the 64 neighbouring floating-point temperatures; the earlier assertion of √(1/ε)
  spacings, 6.7·10⁷, was vacuous), 6.4 to 6.5 potential evaluations per solve;
* the tolerances of the table are read from its header line `meta tolerances`
  (`parse_tolerances`; a missing or malformed T3 §7 row is a contract violation), not
  hard-coded;
* the states of the review of PR #83 (B1, B2, B3, the false `invalid` at 250 K) and the
  uniqueness count around the L1b/R3L fold are tested on the file (`review_states_of_pr83`,
  `uniqueness_in_the_liquid_blend_band`).

The geometric status of the format and the status of this evaluator differ only by the sign
conditions of T3 D10.4 (format section 5); `eval_table` additionally returns `invalid` for
T <= 0 and for a non-positive continued band width, neither of which occurs on the declared
lengths of the file (producer gate `w_gate`).
