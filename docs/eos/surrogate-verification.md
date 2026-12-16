# EOS surrogate verification suite (WP L2-V)

`tests/eos_surrogate/` holds a candidate-agnostic C++ suite; `tools/eos_verify/` holds the
data extraction from the IAPWS release and the report analysis. Any surrogate that satisfies the
`stdg::eos::verify::EosSurrogate` concept (`eos_surrogate.hpp`) runs through `run_suite` in
`suite.hpp`: candidate (A) `s(rho,e)`, candidate (B) `f(rho,T)`, or the blended patches of L2-B/L2-C.
Spec: T3 chapter (merged), D3.1, P3.2, P3.3, P7.3, P9.2/9.3, D10.1.

## Interface

`evaluate(rho, e)` returns an `EosPoint`: status (`in_table`, `extended`, `invalid`), T, p, s, g, c^2,
the first partials of T, p, g and the jet of `s(rho,e)` to order 3. `jet.hpp` builds the point either
from a Helmholtz 3-jet `f(rho,T)` (candidate B) or from the jet of `s` (candidate A, D3.1).
Further members: `claimed()` (the errors the table header claims), `domain()` (phase, T/p range,
temperature bands in which equations are blended, convexity of the footprint). Optional: `interfaces()`
(points on patch edges, equation boundaries and blend edges with the level-set normal) and
`inverse_e(rho, p, guess)`.

## Checks and where each tolerance comes from (D16)

No gate is hand-picked. A limit is one of: the surrogate's own header claim; the IF97 inconsistency
measured with the identical protocol (or taken from release Tables 43/44, extracted from the PDF by
`tools/eos_verify/extract_release_values.py`); floating-point round-off (64 eps or the declared
`consistency_rel`); the Richardson error estimate of a finite-difference stencil.

| Group | Ids | Content |
|---|---|---|
| accuracy | `accuracy.*` | s, T, p/(rho c^2), c^2, c_v, g, c_p, 2nd and 3rd jet vs IF97 on independent Halton states (not fit nodes), per category (bulk, saturation, edges, band); `accuracy.band_profile` for isobars through the 1->3 transition band |
| consistency | `consistency.*` | T = 1/s_e, p from s, Maxwell relations, c^2 from both routes, Gibbs identity, finite-difference checks of jet entries and of c^2 along isentropes |
| saturation | `saturation.*` | Gibbs equality at the saturation line within the documented IF97 inconsistency (Table 44), shifts of p*, T* (P7.3) |
| stability | `stability.*` | negative-definite Hessian of s(v,e) certified cell by cell with Chebyshev coefficient enclosures (`stdg::cheb`); non-concave regions are mapped, never hidden |
| smoothness | `smoothness.*` | value, 1st, 2nd, 3rd derivative jumps across patch edges, equation boundaries and blend edges (quadratic one-sided extrapolation, step ladder), continuity into the extension |
| status | `status.*` | invalid inputs, other phase, finite or invalid, no flicker along rays leaving the table (convex footprints), physical or invalid |
| inverse | `inverse.*` | e(rho,p) at 4 degC where Gamma <= 0: returned root is a root, guess selects the monotone basin, no guess is deterministic, no root gives `invalid` |
| release | `release.*` | the 15 verification states of release Tables 5, 15, 18, 33, 42 and the scalar values of Tables 35, 36 and the B23 point, reproduced by IF97 and by the surrogate at the release's precision |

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

## Running

```
ctest --test-dir build -L eos_verify
STDG_EOS_VERIFY_OUT=/tmp/eosout ./build/tests/eos_surrogate/test_eos_surrogate_if97   # JSON reports
python3 tools/eos_verify/analyze.py /tmp/eosout/*.json --md summary.md --strict
```

`test_eos_surrogate_fixture` runs a Chebyshev patch fixture clean (all checks pass) and with known
defects (degree too small, non-concave patch, offset or coarse glue, wrong status flags, quintic
instead of septic blend weight, inverse that ignores the guess); each defect must be caught by the
check responsible for it.

## Plugging in L2-B / L2-C

Write a class with the members above, add a test next to `test_eos_surrogate_if97.cpp` that calls
`run_suite(sur, options, data_dir, &cert_cfg, true)` and put the header claims of the table into
`claimed()`. Declare `Domain::bands` for blend zones and return `InterfacePoint`s for every patch edge
and blend edge (kind `blend_lateral` for the band-normal edges of overlaps).
