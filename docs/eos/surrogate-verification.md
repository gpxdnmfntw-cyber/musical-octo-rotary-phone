# EOS surrogate verification suite (WP L2-V)

`tests/eos_surrogate/` holds a candidate-agnostic C++ suite; `tools/eos_verify/` holds the
data extraction from the IAPWS release and the report analysis. Any surrogate that satisfies the
`stdg::eos::verify::EosSurrogate` concept (`eos_surrogate.hpp`) runs through `run_suite` in
`suite.hpp`: candidate (A) `s(rho,e)`, candidate (B) `f(rho,T)`, or the blended patches of L2-B/L2-C.
Spec: T3 chapter (`docs/theory/T3-if97-surrogates.md`), D3.1, P3.2, P3.3, P7.3, P9.2/9.3, D10.1, §7; ADR 0030, 0034, 0035.

## Interface

`evaluate(rho, e)` returns an `EosPoint`: status (`stdg::euler::eos_status`, aliased as
`stdg::eos::verify::Status`, D34 item 5: `in_table`, `extended`, `invalid`), T, p, s, g, c^2,
the first partials of T, p, g and the jet of `s(rho,e)` to order 3. `jet.hpp` builds the point either
from a Helmholtz 3-jet `f(rho,T)` (candidate B) or from the jet of `s` (candidate A, D3.1).
Further members: `claimed()` (the errors the table header claims; reported, never a limit), `domain()`
(phase, T/p range, temperature box of the transition bands, convexity of the footprint). Optional:
`in_transition_band(rho, e)` (the per-phase indicator of ADR 0035 §3, WP-EOS1), `interfaces()` (points
on patch edges, equation boundaries and blend edges with the level-set normal) and
`inverse_e(rho, p, guess)`.

## Where each limit comes from (D16)

**Accuracy: the T3 §7 targets.** The accuracy rows are gated by the tolerance table of T3 §7
(decision D-1), which ADR 0035 §1 confirms as declared offline fit targets: |δT| ≤ 1 mK,
|δp| ≤ 10⁻⁶ ρc², |δc²|/c² ≤ 10⁻⁴, |δc_v|/c_v ≤ 10⁻⁴, the third-derivative row
max(|δ(ρ ∂_ρ c²)|, |δ(c_v T ∂_e c²)|) ≤ 5 × 10⁻² c², and the g row |δg|_(p,T) ≤ ½ Δs₁₂(min(T, 623.15 K)) ·
0.35 mK with the clamp of ADR 0035 §1 (`Targets` in `eos_surrogate.hpp`). δg at fixed (p,T) is formed
to first order from the measured errors at fixed (ρ,e): δg − δp/ρ + s δT (= −T δs for (A), P7.3).
s, c_p, the second-derivative tensor and the scaled third-derivative tensor have no T3 row and are
reported. The header claims (`ClaimedErrors`) are reported next to the measurement as
`claim.*` = measured/claimed; they never widen a limit, so an honest header on a table that misses the
targets fails (`negative_control_honest_header_too_coarse_fails`).

**Transition bands: ADR 0035 §2.** The T3 §7 rows are not claimed inside a transition band. Band states
are taken out of every row above and out of the global maxima, and get their own statistics
(`accuracy.band`, `accuracy.band_stability`, `accuracy.band_profile`, notes `band.*` per temperature
range: below 623.15 K, 623.15 to 650 K, from 650 K) against the band statement of ADR 0035 §2: up to
1.0 K, 9.4 % in c², 8.5 % in c_v, every state stable (`BandTargets`). A state is a band state if the
surrogate's `in_transition_band` says so; a surrogate without the indicator (the IF97 reference, the
fixture) falls back to the temperature box `Domain::bands`. In `check_saturation` the rows whose liquid
or vapour state is a band state are reported (`saturation.band_dg`) and held only to the band-revision
condition of ADR 0035 §3, |T* − T_s| ≤ 0.165 K (`saturation.band_Ts`); outside the bands Δg is held to
twice the g row.

**Other limits.** The IF97 inconsistency measured with the identical protocol (or taken from release
Tables 43/44); floating-point round-off; the Richardson error estimate of a finite-difference stencil.
Smoothness jumps are bounded by the same-protocol IF97 jump plus twice min(claim, target) per side.

### Declared constants

These numbers are chosen, not derived. They are declared here with the reason (D16 allows them in
tests and offline checks when declared):

| Constant | Where | Reason |
|---|---|---|
| 64 eps | identity checks (`consistency.*`), extension edge | round-off of a few dozen floating-point operations; the surrogate's `consistency_rel` replaces it when larger |
| 10 × `consistency_rel`, at least 1e-14 | `solve_Tp` (saturation rows) | Newton stopping level one decade above the declared evaluation round-off |
| 5 × Richardson estimate + 16 max(eps, `consistency_rel`) max\|v\|/h | finite-difference checks | covers the next error term of the 4th-order stencil and the cancellation of the difference quotient |
| 1.5 × measured maxima | `measure_claims` in the fixture test | how the fixture writes its header; the header is only reported |
| `T_13` − 30 K to 646 K | `If97Reference` liquid band box | extra samples near the region 1 → 3 boundary of the reference (T3 R9.4: tens of kelvin); the reference has no blend |
| 1e-9 … 1e-6 | `If97Reference::claimed()` | round-off floor of the IF97 inversion (4 eps × condition numbers rounded up to a power of 10); reported only |
| 0.165 K | band saturation rows, pressurizer test | half the 0.33 K pressurizer tolerance (ADR 0023 §11, ADR 0035 §3); derived from the gate, listed here for completeness |

The former `accuracy.cp` and `accuracy.second` limit of 4 × max(c_v, c²) was a chosen constant; both are
now reported.

## Groups

| Group | Ids | Content |
|---|---|---|
| accuracy | `accuracy.*` | T, p/(rho c^2), c^2, c_v, g, grad c^2 vs IF97 on independent Halton states (not fit nodes) in single-equation zones, against T3 §7; s, c_p, 2nd and 3rd jet reported; band states separately (`accuracy.band*`) |
| claim | `claim.*` | measured maximum over the header claim, per quantity (reported) |
| consistency | `consistency.*` | T = 1/s_e, p from s, Maxwell relations, c^2 from both routes, Gibbs identity, finite-difference checks of jet entries and of c^2 along isentropes |
| saturation | `saturation.*` | Gibbs equality at the saturation line outside the bands within twice the g row, shifts of p*, T* (P7.3); band rows reported and held to 0.165 K in T* |
| stability | `stability.*` | negative-definite Hessian of s(v,e) certified cell by cell with Chebyshev coefficient enclosures (`stdg::cheb`); non-concave regions are mapped, never hidden |
| smoothness | `smoothness.*` | value, 1st, 2nd, 3rd derivative jumps across patch edges, equation boundaries and blend edges (quadratic one-sided extrapolation, step ladder), continuity into the extension |
| status | `status.*` | invalid inputs, other phase, finite or invalid, no flicker along rays leaving the table (convex footprints), physical or invalid |
| inverse | `inverse.*` | e(rho,p) at 4 degC where Gamma <= 0: returned root is a root, guess selects the monotone basin, no guess is deterministic, no root gives `invalid` |
| release | `release.*` | the 15 verification states of release Tables 5, 15, 18, 33, 42 and the scalar values of Tables 35, 36 and the B23 point, reproduced by IF97 and by the surrogate (T3 targets + print rounding); only when the release values were extracted (below) |

The routing-layer exclusion (`accuracy.routing_layer`: states that two IF97 equations both solve) is
applied to `If97Reference` only; a table surrogate cannot use it to remove samples.

## D35 pressurizer measurement

`test_eos_surrogate_pressurizer` measures the saturation pair of the shipped L2-A tables
(`data/eos/if97_surrogate_{A,B}.txt`, format v1) at 15.513 MPa, as ADR 0035 §3 requires before M2. The
tables are read with `stdg::eos::table::load()` and evaluated through `table::evaluate()`, the
conformance oracle of D34. The pair is the Maxwell line of the two phase potentials (Newton on
p_l = p_v = P, T_l = T_v, g_l = g_v with the analytic Jacobian of the stored 3-jet). Gate: both states
`in_table`, and |T_sat − T_s(P)| ≤ 0.165 K against IF97 region 4. Reported: ρ′, ρ″, h′, h″ against
region 4 with regions 1/2, the shift against the regions-1/2 Maxwell line, the transition-band
indicator per phase (a blend zone between patches of different IF97 equations), and a sweep from 1 to
21 MPa. Result at the time of writing:

| | T_sat [K] | ρ′ | ρ″ | h′ [kJ/kg] | h″ [kJ/kg] | band l/v |
|---|---|---|---|---|---|---|
| IF97 region 4 (+ regions 1/2) | 618.00910 | 594.1167 | 102.0643 | 1630.364 | 2595.826 | |
| IF97 Maxwell line, regions 1/2 | 618.01215 | 594.1013 | 102.0585 | 1630.391 | 2595.869 | |
| table A | 618.00927 | 594.0993 | 102.0654 | 1630.406 | 2595.820 | 0 / 1 |
| table B | 618.00957 | 594.0990 | 102.0649 | 1630.225 | 2595.824 | 1 / 1 |

T_sat is within 0.17 mK (A) and 0.48 mK (B) of region 4, about 350 times inside the 0.165 K
band-revision condition; the sweep stays within 2.2 mK. The liquid of table A is not in its liquid
band at this pressure (A's band is in e, 1.5315–1.5839 MJ/kg; e′ = 1.604 MJ/kg), so ADR 0035 E5 holds for
B only.

### Honest labelling of certificates

A cell enclosure is `exact` when the top two Chebyshev coefficient layers are at round-off (the
function is a polynomial of the sampled degree; the enclosure is then a proof up to 8 eps), otherwise
it is `resolved`: the coefficient tail is estimated geometrically. A resolved certificate is strong
evidence, not a proof; the report states how many cells of each kind exist.

### Spinodal region

For IF97 region 3 the metastable extension is intentionally non-concave inside the spinodal. The
suite maps certified concave, certified non-concave and undecided cells and compares them with the
analytic IF97 criterion (c_v > 0 and (dp/drho)_T > 0). The non-concave area is reported in
`stability.nonconcave_area`; a surrogate must show the same region and no other.

## Release values (D30)

The verification values of IAPWS R7-97(2012) are not in the repository: the release states no
redistribution terms (ADR 0030 §1.3). `tools/eos_verify/extract_release_values.py` reads them from the
official PDF (SHA-256 pinned in the script) into the build tree. Configure with
`-DSTDG_IAPWS_R7_97_PDF=/path/to/IF97-Rev.pdf` (or the environment variable of that name); ctest then
runs the fixture `eos_verify_release_extract` before the suite. Without it the `release.*` checks and the
Table 44 reproduction are skipped, and the reports carry the note `release_skipped`.

## Running

```
cmake -S . -B build -DSTDG_IAPWS_R7_97_PDF=/path/to/IF97-Rev.pdf   # optional: release.* checks
ctest --test-dir build -L eos_verify                                  # -LE slow skips the IF97 reference run
STDG_EOS_VERIFY_OUT=/tmp/eosout ./build/tests/eos_surrogate/test_eos_surrogate_if97   # JSON reports
python3 tools/eos_verify/analyze.py /tmp/eosout/*.json --md summary.md --strict
```

`test_eos_surrogate_fixture` runs a Chebyshev patch fixture clean (all checks pass) and with known
defects (degree too small with an honest header, a c² deviation confined to the band, non-concave
patch, offset or coarse glue, wrong status flags, quintic instead of septic blend weight, inverse that
ignores the guess); each defect must be caught by the check responsible for it.

## Plugging in L2-B / L2-C

Write a class with the members above, add a test next to `test_eos_surrogate_if97.cpp` that calls
`run_suite(sur, options, data_dir, &cert_cfg, true)` and put the header claims of the table into
`claimed()` (they are reported). Provide `in_transition_band(rho, e)` from the table's band list (a
blend between patches of different IF97 equations), declare `Domain::bands` for sampling, and return
`InterfacePoint`s for every patch edge and blend edge (kind `blend_lateral` for the band-normal edges of
overlaps). WP-EOS1 (#125) runs its conformance test on the states of this suite; the status enum is
already the one of D34.
