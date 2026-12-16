# Runtime EOS, candidate (B): Helmholtz surrogate f(ρ, T)

Work package L2-C (issue #54, tracking #51). Code: `include/stdg/eos/surrogate_b/`,
`include/stdg/cheb/jets.hpp`. Tests: `tests/surrogate_b/test_surrogate_b_*.cpp`,
`tests/surrogate_b/bench_surrogate_b.cpp`, `tests/cheb/test_cheb_jets.cpp`.
Specification: T3 chapter (`docs/theory/T3-if97-surrogates.md`) §4, §8–§12 and the lead
rulings on PR #20; EOS concept of L1-A (`include/stdg/euler/eos.hpp`, final version on issue #51).

## 1. What is implemented

| Header | Content |
|---|---|
| `cheb/jets.hpp` | `stdg::cheb::basis_jets`: T_n and its derivatives up to order 3, runtime degree, generic scalar |
| `surrogate_b/table.hpp` | data layout (`patch`, `phase_table`, T3 §12.2) and evaluation of f(ρ,T) with all partials up to order 3: patch map with shear in either coordinate, ln ρ or ρ, carried `T ln ρ` term, continuation on declared intervals (T3 D10.1), blend along one coordinate (T3 D9.4) |
| `surrogate_b/thermo.hpp` | p, e, s, g, c_v, c² and derivatives in (ρ,T) (T3 D4.1); transformation to (ρ,e) by the implicit function theorem (T3 P4.2), including the second partials of p and T |
| `surrogate_b/inversion.hpp` | scalar root solve with exact stopping conditions |
| `surrogate_b/eos.hpp` | `helmholtz_eos`: option (i) `eval(ρ, e [, T_start])`, option (ii) `natural(ρ, T)` + `energy_constraint`, batched overloads, `pressure` / `internal_energy` of the L1-A concept |
| `surrogate_b/euler_adapter.hpp` | adapters to `stdg::euler::Eos`: `euler_eos` (stateless) and `euler_eos_warm` (one object per evaluation point, keeps the last T); both declare `warm_start_bytes_per_point` and `temperature(ρ, e)` for the L2-BM harness (`docs/eos/benchmark-protocol.md` §3.6) |

**D15.** Table data are Chebyshev coefficients only (potential, band curves, blend weight).
They are evaluated through `stdg::cheb` and only at arguments in [-1, 1]: outside a patch the
reference coordinate is clamped and the continuation is built from the derivatives of the
series at the clamped point. This is the same C³ function as the stored edge and corner
pieces of T3 D10.1, which are linear images of the same coefficients; when the L2-A table
carries those pieces, either form can be evaluated. The truncated power-series algebra in
`jet.hpp` is a pointwise chain-rule device, not a representation.

**Status (T3 D10.4).** `in_table`: all reference coordinates of the active patches in
[-1, 1]. `extended`: a coordinate in a declared extension interval. `invalid`: beyond a
declared interval, band half-width ≤ 0, ρ ≤ 0, T ≤ 0, c_v ≤ 0, c² ≤ 0, a non-finite result,
or no solution of e_B(ρ,T) = e on the declared set. All outputs of an invalid evaluation are
NaN. The conditions are geometry and exact signs; nothing is clipped and there is no margin.

**Scalar types.** `eval` and `natural` are templates on the scalar: `real`, first-order dual
numbers (the type needs only arithmetic with itself and `real`, and `value()`; no
transcendental functions), and `std::complex` for complex-step tests. For a non-real scalar
the inner solve runs on the real values and one Newton step in the scalar's arithmetic
carries the first-order part to T.

**Table format.** The L2-A format was not available when this was written. The structs in
`table.hpp` mirror T3 §12.2 field by field; the L2-A loader has to fill them. The test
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
* (c) a full Newton step on one side of the root does not strictly decrease |φ| — impossible
  for an increasing function in exact arithmetic, hence the round-off floor — **and** φ has
  the opposite sign at one of the points T + 2ᵏ·step, k = 1, 2, …, probed until the sign
  changes or the declared set ends;
* (d) the bracket has collapsed to neighbouring floating-point numbers.

The value returned is the evaluated T with the smallest |φ|. An iterate that is `invalid`
halves the step until it can be evaluated or the halved step vanishes in floating point (then:
no solution on the declared set, `invalid`). The number of halvings and of iterations is not
capped by a chosen constant; termination follows from strict decrease of |φ| or strict
shrinking of the bracket.

Without the sign-change requirement in (c), a region where e_B is not increasing in T (which
exists in extension intervals) can end a solve at a point that is not a root, with a valid
status. That variant is available as `stagnation_rule::plain` and is measured below; the
default is `enclosed`.

**Start value.** Stateless: from the band curves of each patch whose band contains ρ (centre
of the band at this ρ; for a patch sheared in density a bisection on the stored centre line
that ends on the geometric condition "inside the band"). The candidate with the smallest |φ|
starts the solve, the others enter the bracket. Warm: a caller-supplied T (falls back to the
stateless start if that T is invalid or the solve from it fails).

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
The machine is shared: timings vary by tens of percent between runs (ranges below are over four runs); evaluation counts are deterministic.

**Kernel cost** (one potential evaluation):

| Table (terms) | e_B, c_v only (order 2) | all outputs and derivatives (order 3) = option (ii) |
|---|---|---|
| liquid (9 × 9, two patches) | 0.59–0.66 µs | 1.8–1.9 µs |
| vapour (17 × 17) | 0.80–0.98 µs | 2.2–2.4 µs |
| region 3 (13 × 9) | 0.57–0.87 µs | 1.7–2.7 µs |

**Option (i), mean inner evaluations (start samples included) and cost relative to (ii):**

| Start | liquid | vapour | region 3 |
|---|---|---|---|
| stateless | 5.82 (3.5–3.9×) | 6.10 (3.6–3.8×) | 5.76 (2.3–3.7×) |
| warm, start error ≈ 10⁻⁷ K | 3.54 (2.6×) | 3.91 (2.8–2.9×) | 3.76 (1.9–3.1×) |
| warm, 1 mK | 4.48 | 4.69 | 4.64 |
| warm, 0.1 K | 4.67 (2.9–3.2×) | 4.93 (3.3×) | 4.82 (2.3–3.4×) |
| warm, 1 K | 5.48 (3.1–3.4×) | 5.39 (3.3–3.7×) | 5.61 (2.4–3.9×) |
| warm, 5 K | 5.60 | 5.70 | 5.80 |

Largest count observed: 11 or more evaluations in 14 of 12000 stateless solves. With
`stagnation_rule::plain` the means are lower by 0.14–0.16 (liquid), 0.7 (vapour) and 0.33
(region 3).

Reading:

* The warm start saves 2.0–2.3 evaluations against the stateless start when the stored T
  is the previous solution, and little once the start error exceeds 1 K (the stateless start
  is typically within tens of kelvin and Newton is quadratic).
* Reaching the round-off floor by exact events costs 1.5–2 evaluations beyond the point
  where a 10⁻¹³ relative tolerance (T3 §4) would stop: one evaluation to see that the step no
  longer improves, and the enclosure or bracket collapse. From a start error of 10⁻⁷ K the
  solve needs 3.5–3.9 evaluations although one Newton step already reaches round-off.
* Stopping events, stateless, default rule: liquid φ = 0 28 %, step vanished 29 %, enclosed
  stagnation 7 %, collapse 36 %; vapour 63 % / 0 % / 17 % / 20 %; region 3 35 % / 0 % / 24 % / 41 %.
  In the vapour the round-off of e_B exceeds c_v times half the spacing of T, so (b) never
  occurs.
* Energy consistency: |e_B(ρ,T) − e| / |e| ≤ 5.9·10⁻¹⁵ (liquid), ≤ 6.9·10⁻¹⁶ (vapour, region 3).

**History dependence of the warm start** (`tests/surrogate_b/test_surrogate_b_inversion.cpp`, 12000 solves per
table from start errors ±10⁻⁶ … ±10 K, compared with the stateless result at the same
(ρ, e)):

| | liquid | vapour | region 3 |
|---|---|---|---|
| T bitwise equal to the stateless result | 84 % | 28 % | 57 % |
| largest difference in T (spacings of T) | 15 | 21 | 6 |
| mean difference (spacings) | 0.39 | 2.25 | 0.60 |
| largest |Δp| / (ρ c²) | 1.6·10⁻¹⁵ | 2.3·10⁻¹⁵ | 1.2·10⁻¹⁵ |

So with a warm start F(u) is not bitwise reproducible, and depends on the stored T at the
level of 10⁻¹⁵ relative in the pressure. That is round-off, not the 10⁻¹³ of a tolerance-based
stop that T3 §11.2 note (i) assumed when it estimated the noise seen by a difference-quotient Jv. The stateless evaluation is bitwise reproducible (tested).
Memory of the warm start: one real per padded evaluation node and table phase, i.e.
(2N+2)·n_s per element and phase per T3 §12.3, owned by the caller (`eval(ρ, e, T, out)`
updates the array in place). That array is also state that a rejected line-search trial
must not leave behind: the caller has to keep the array of the last accepted iterate, which
doubles the memory or needs a copy per accepted step.

**Model problem** (find (ρ, e) with p = p*, e + p/ρ = h*; Newton with exact Jacobian from a
neighbouring state; 400 problems per table):

| | Newton iterations (i) / (ii) | potential evaluations per problem (i) | (ii) |
|---|---|---|---|
| liquid | 2.91 / 2.90 | 13.9 order-2 + 3.9 order-3 | 3.9 order-3 |
| vapour | 2.64 / 2.86 | 12.9 order-2 + 3.6 order-3 | 3.9 order-3 |

Both formulations reach the same solution (agreement 10⁻¹²) in the same number of Newton
iterations; (ii) spends one potential evaluation per residual, (i) about 3.5 more order-2
evaluations per residual with the warm start. This is a 0-D collocation problem, where the
padding issue of §2 (ii) item 2 does not arise.

## 4. Choice

* **Default: option (i), stateless.** It keeps the residual layout of L1-B and the
  preconditioner of L1-E unchanged, makes F(u) a bitwise reproducible function of u, needs no
  memory, and satisfies the L1-A concept (one `pressure` call per state, a function of
  (ρ, e)). Cost: 2.3–3.9 times one natural-variable evaluation.
* **Warm start: available, caller-owned, off by default.** It brings the cost to 1.9–3.1
  times one evaluation when the stored T is the previous solution. Its history effect is at
  round-off; its cost is the memory and the bookkeeping across rejected steps.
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
2. **Exact stopping versus evaluations.** The `enclosed` rule costs 0.15–0.7 evaluations per
   solve over `plain`. A decision whether the guarantee is worth it belongs to the lead.
3. **p ≤ 0.** The L1-A kernels treat p ≤ 0 as invalid; the T3 liquid domain reaches −4 MPa
   (D2.5). This evaluator returns such states as `in_table` / `extended`; one of the two
   has to change.
4. **`internal_energy(ρ, p)`** solves p_B(ρ,T) = p on the branch of the start temperature;
   near the density maximum of liquid water (p_T = 0) the inverse is not unique and NaN can
   be returned. A (p, T) → ρ entry point is the natural one for initial and boundary data
   and is not part of the concept.
5. **L2-A format.** Loader from the L2-A file format into `phase_table`; evaluation of the
   stored edge/corner pieces if the format carries them.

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
  6.3 to 6.4 potential evaluations per solve.

The geometric status of the format and the status of this evaluator differ only by the sign
conditions of T3 D10.4 (format section 5); `eval_table` additionally returns `invalid` for
T <= 0 and for a non-positive continued band width, neither of which occurs on the declared
lengths of the file (producer gate `w_gate`).
