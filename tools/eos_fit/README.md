# tools/eos_fit — IF97 Chebyshev surrogate tables (WP L2-A, issue #56)

Offline pipeline that builds the IAPWS-IF97 surrogate tables of both candidates of PLAN.md D4:
(A) the entropy `s(ρ,e)` and (B) the Helmholtz energy `f(ρ,T)`, for liquid and vapour including metastable states,
region 3 to 25 MPa and the near-critical band. Spec: T3 (`docs/theory/T3-if97-surrogates.md`, merged with #20),
lead rulings on #20. Output format: `docs/eos/table-format.md` (version 1). C++ reader:
`include/stdg/eos/table/table.hpp`.

## Run

```
cmake -S . -B build -DSTDG_WERROR=ON && cmake --build build -j2 --target if97_eval
python3 -m venv .venv && .venv/bin/pip install -r tools/eos_fit/requirements.txt
cd tools/eos_fit
OMP_NUM_THREADS=1 ../../.venv/bin/python build_tables.py        # data/eos/if97_surrogate_{A,B}.txt + build_report.txt
OMP_NUM_THREADS=1 ../../.venv/bin/python convergence.py         # data/eos/convergence_report.txt
OMP_NUM_THREADS=1 ../../.venv/bin/python build_tables.py --check  # regenerate; byte-for-byte comparison with the files
```

`if97_eval` is found in `build*/src/eos/` or via `IF97_EVAL=/path/to/if97_eval`. Runtime: build ~2 min, convergence
study ~15 min (single thread).

## What it does

| Step | Module | Method |
|---|---|---|
| IF97 data | `if97src.py` | merged C++ reference implementation through `if97_eval` (batch, stdin): `s` at `(ρ,e)` (A), `f` at `(ρ,T)` (B), Helmholtz 3-jets for verification; inversions checked at rounding level |
| Layout | `layout.py` | T3 layout: liquid chain L1a \| L1b \| R3L in `z` (= e or T), vapour chain V2a \| V2b \| R3V in `ln ρ`; sheared patches with band curves `a`, `w` (least-squares Chebyshev fit of the domain boundary, shifted outward, T3 R8.3 — geometry, not IF97 table data); region 3 in linear ρ with `n₁RT ln ρ` carried |
| Fit | `layout.fit_patch`, `cheb.py` | tensor CGL nodes, 2D DCT-I interpolation (no least squares) |
| Extension | `model.Patch` | order-3 clamped Taylor continuation stored as Chebyshev pieces on declared intervals, exact linear images of the coefficients; band-curve continuation with the T3 P10.3 positivity gate |
| Blend | `model.Phase`, `cheb.py` | septic smoothstep in Chebyshev form `1/2 + 1225/2048 T1 − 245/2048 T3 + 49/2048 T5 − 5/2048 T7`, verified in exact arithmetic (sympy) against the classical polynomial, end values and flatness; quintic likewise |
| Verification | `verify.py` | T3 §7 rows on the common claimed-domain state sets (interior, edges, corners) at the reference input `(ρ,e)`; (B) through its inner Newton started 1 K off; reference third-derivative quantities from exact IF97 jets (no differencing); blend-zone stability (`c_v > 0`, `(∂p/∂ρ)_T > 0`, `c² > 0`) on states inside each band; states at ±1 ulp of every band edge over the full claimed transverse range (`in_table` and stable); extension sweeps along all edges and corners (status, finiteness, `C³`, boundedness, `invalid` beyond `d_max`); join of stored pieces (reported); D19 stability indicator on the extension (reported) |
| Output | `tablefile.py` | format v1, SHA-256, provenance, per-patch errors, conformance vectors; read back and replayed |

## Choices and where they come from

- Patch layout, domains, extension lengths, bands, degrees: T3 D2.5, D9.4, D10.1, §11.4. The degrees are the smallest
  square degrees in {8, 12, …, 36} that meet every T3 §7 row; `convergence.py` re-derives them.
- Accuracy targets: T3 §7 (approximation targets of the offline tables; nothing here is a solver setting, D16). The
  third-derivative row (5e-2) is provisional: it is reported, never gated.
- Structural checks that fail the build are identities (weight identities in exact arithmetic, file round trip) and
  exact conditions (status, finiteness, sign of `c_v`, `(∂p/∂ρ)_T`, `c²` in blend zones and at band edges). The piece
  identity is certified by the C++ reader with a derived rounding bound (format §8).
- Table-geometry and target choices (`DP_MARGIN`, `DT_MARGIN`, `CURVE_DEG`, `FIT_WINDOW`, `DMAX`, `THETA_GATE`, the
  region-3 temperature ranges, the 0.35 mK g-row origin) are recorded in `meta geometry` together with the realised
  P10.3 `θ` per side (D16: chosen constants are reported). R3V spans 596–700.3 K so that the vapour transition band is
  `in_table` up to the top of the vapour domain (review of #72, B3).

Licence: MIT (this directory and the generated tables). The IF97 equations are from the IAPWS release R7-97(2012).
