# EOS surrogate table format, version 1

Status: **normative** for the runtime evaluators L2-B (candidate (A), `s(ρ,e)`, branch `claude/l2-eos-a-srhoe`) and
L2-C (candidate (B), `f(ρ,T)`, branch `claude/l2-eos-b-frhot`).
Producer: `tools/eos_fit` (WP L2-A, issue #56). Reader, validation and a reference evaluator of the stored function:
`include/stdg/eos/table/table.hpp`.
Theory: T3 (`docs/theory/T3-if97-surrogates.md`, as merged; the commit used by a table is in its `meta spec`): D2.5 (domains),
§8.2 (coordinates), D9.4 (chain of patches, 2D blend), D10.1–D10.4 (extension, status), §12.2 (data layout).

The integer on line 1 is the format version. Any change that alters a value computed by a conforming evaluator bumps it.
Readers reject versions they do not know.

## 1. What a file contains

One file holds one candidate for both water phases. Per phase it defines one function, the **physical potential**

| candidate | potential `ψ` | natural variables `(ρ, z)` |
|---|---|---|
| A | specific entropy `s` [J/(kg K)] | `ρ` [kg/m³], `z = e` [J/kg] |
| B | specific Helmholtz energy `f` [J/kg] | `ρ` [kg/m³], `z = T` [K] |

All other properties follow from `ψ` and its derivatives by T3 D3.1/P3.2 (A) or D4.1/P4.2 (B); they are not stored.
Every stored number that describes a function is a Chebyshev coefficient (PLAN.md D15). No stored series is ever
evaluated outside its declared interval `[−1, 1]` (lead ruling 1).

## 2. Patch

A patch is a sheared tensor Chebyshev series with its continuation. Notation as T3 §10.2.

**Density coordinate** `t = ln ρ` (`dens log`) or `t = ρ` (`dens lin`, region 3).

**Primary and sheared coordinates.**

| `shear` | primary (affine) | sheared | used for |
|---|---|---|---|
| `d` | `u = (z − u0)/hu` | `X = (t − a(u))/w(u)` | liquid bands (region 1) |
| `z` | `u = (t − u0)/hu` | `X = (z − a(u))/w(u)` | vapour (region 2) and region 3 |

`a(u) = Σ_k a_k T_k(u)`, `w(u) = Σ_k w_k T_k(u)` (band centre and half-width) are stored on `u ∈ [−1, 1]`; `w > 0`
there is certified by the reader (section 8), not sampled.

**Patch function** on `(X, u) ∈ [−1, 1]²`:

```
S(X, u) = Σ_{i=0}^{nX} Σ_{j=0}^{nu} c_ij T_i(X) T_j(u)        (first index: X; second: u)
```

**Physical potential of the patch** (carried logarithmic part, coefficient `κ` = `carried`):

```
(A)  s = S − κ R ln ρ          (B)  f = S + κ R T ln ρ          R = 461.526 J/(kg K)
```

`κ = 0` for region-1 liquid patches, `1` for region-2 vapour patches (ideal part, T3 §8.2), `n_1 = 1.0658070028513` for
region-3 patches (the `n_1 ln δ` term of the region-3 equation; the additive constant `−n_1 R ln ρ_c` is part of `S`).

The coefficients `c_ij` are obtained by interpolation at the tensor CGL nodes `X_i, u_j = cos(π i/N)` with a 2D DCT-I
(not least squares) of IF97 values computed by the merged reference implementation (`if97_eval`): `s` at `(ρ, e)`
(inversion `T(ρ,e)` converged to rounding) for (A), `f` at `(ρ, T)` for (B), minus the carried part.

## 3. Extension of a patch (T3 D10.1)

Every patch declares extension lengths `dX > 0` and `du > 0`. With `σ = sign`, `d_X = |X| − 1`, `d_u = |u| − 1`:

* **Band curves past `u = ±1`.** For `0 < d_u ≤ du`: `a(u) = Σ_{m≤r} α^±_m T_m(τ_u)`, `w(u) = Σ_{m≤r} β^±_m T_m(τ_u)`,
  `τ_u = 2 d_u / du − 1`. These are the order-`r` Taylor polynomials of `a`, `w` at `u = ±1` in Chebyshev form. The
  producer halves `du` until `β^±_0 − Σ_{m≥1}|β^±_m| ≥ θ w(±1)` with the build-time choice `θ = ½` (T3 P10.3), so
  `w > 0` on the whole declared range: no pole. The values of the left-hand side are recorded (`w_gate`, informational);
  the reader recomputes them from the stored `β` and requires them to be certifiably positive (section 8). The
  realised `θ = w_gate / w(±1)` of every side is reported in `meta geometry`.
* **Patch function outside `[−1,1]²`.** Nine pieces indexed by `(sx, su) ∈ {−1,0,1}²`, where `sx = 0` means
  `|X| ≤ 1` and `sx = ±1` means `X` beyond `±1` (same for `su`). Piece `(0,0)` is the interior series `c`. Piece
  `(sx,su)` is a tensor series `Σ g_ij T_i(λ_X) T_j(λ_u)` with
  `λ_X = X` if `sx = 0`, else `λ_X = 2 d_X / dX − 1`; `λ_u = u` if `su = 0`, else `λ_u = 2 d_u / du − 1`.
  Its degree is `nX` (resp. `nu`) in an interior direction and `r` in an extended one. It equals the order-`r` clamped
  Taylor expansion of `S` (T3 D10.1(3)); it is the linear image `L_X c L_uᵀ` of `c`, where
  `L = M E` per extended direction: `E_ik = σ^{k} T_k^{(i)}(1)` (edge jet in the outward variable `d`) and
  `M_mi` = Chebyshev coefficient `m` (in `τ = 2d/d_max − 1`) of `d^i/i!`. `M` is built exactly: the coefficients of
  `(τ+1)^i` are dyadic rationals obtained by repeated multiplication with `T_0 + T_1`
  (`τ T_k = (T_{k+1} + T_{|k−1|})/2`), then scaled by `(d_max/2)^i / i!`. The reader recomputes every piece.
* **Derivatives** in an extended direction: `∂/∂X = (2 σ_X / dX) ∂/∂λ_X`, likewise for `u`.
* **Interval guard.** An evaluator computes `d = |x| − 1`, tests `d ≤ d_max` and clamps `λ = 2d/d_max − 1` to `[−1, 1]`.
  This keeps every series inside its interval for any `d_max`, dyadic or not (rounding in `2d/d_max` can otherwise
  exceed 1 by an ulp).
* `r = 3` (m_F = 2, ruling D-4): the potential is `C³` across every edge and corner.

**Geometric status of a patch evaluation.**

| status | condition |
|---|---|
| `in_table` (0) | `|X| ≤ 1` and `|u| ≤ 1` |
| `extended` (1) | not `in_table`, `|X| − 1 ≤ dX`, `|u| − 1 ≤ du` |
| `invalid` (2) | otherwise, or non-finite input, or `ρ ≤ 0` |

`u` is computed first; if `|u| − 1 > du` the band curves are not evaluated and the result is `invalid`.

## 4. Phase table: chain of patches (T3 D9.4)

A phase is an ordered chain `P_0 … P_{n−1}` along **one blend coordinate** `ζ`:
`coord z` (`ζ = e` for (A), `ζ = T` for (B); liquid) or `coord lnrho` (`ζ = ln ρ`; vapour). Between `P_i` and `P_{i+1}` a
band `(ζ_i⁻, ζ_i⁺)` is declared, bands increasing and disjoint. Zones:

| zone | condition | value |
|---|---|---|
| pure `0` | `ζ ≤ ζ_0⁻` | `ψ_0` |
| blend `i` | `ζ_i⁻ < ζ < ζ_i⁺` | `ψ_{i+1} + ω_i (ψ_i − ψ_{i+1})` |
| pure `i+1` | `ζ_i⁺ ≤ ζ ≤ ζ_{i+1}⁻` (last: `ζ ≥ ζ_{n−2}⁺`) | `ψ_{i+1}` |

with `ψ_i` the **physical** potential of patch `i` (carried part included), `t = 2(ζ − ζ_i⁻)/(ζ_i⁺ − ζ_i⁻) − 1 ∈ (−1, 1)`
and `ω_i = 1 − W(t)`, `W(t) = Σ_{k=0}^{7} ω_k T_k(t)` the septic smoothstep in Chebyshev form (review of #20 B2.2,
confirmed in exact arithmetic by `tools/eos_fit` and by the reader):

```
W(t) = 1/2 + (1225/2048) T1 − (245/2048) T3 + (49/2048) T5 − (5/2048) T7
```

`W(−1) = 0`, `W(1) = 1`, `W^{(m)}(±1) = 0` for `m ≤ 3`, so the blend is `C³`. Derivatives of `ω_i` are derivatives of
this series times powers of `2/(ζ_i⁺ − ζ_i⁻)` and, for `coord lnrho`, of `∂ζ/∂ρ = 1/ρ` (chain rule). The weight
depends on `(ρ, z)` only through `ζ` (T3 D9.4(ii)); the bands are strips across the whole table, so at most two patches
are active and there are no corner weights. **Status of a blended evaluation = the worse of the two patch statuses.**

## 5. Evaluator obligations (status, T3 D10.4)

An evaluator (L2-B, L2-C) combines the geometric status above with the exact sign conditions of T3 D10.4: the result is
`invalid` if `T ≤ 0` (for (A): `s_e ≤ 0`), `c² ≤ 0`, or any output is non-finite; for (B) also when the inner solve for
`T(ρ, e)` does not converge on the declared set. For `invalid`, no number is returned (outputs NaN). There are no tuned
margins (D16). Negative pressure is admissible where these conditions hold (D19).

**Stability indicator (D19, ADR 0019).** Next to the status, an evaluator reports whether `c_v > 0` and
`(∂p/∂ρ)_T > 0` (T3 P3.3). It does not change the status: an `extended` state that fails either condition stays
`extended` (admissible and reported), and `in_table` states of the claimed domain satisfy both (verified by the
generator in the pure zones, the blend bands and at ±1 ulp of every band edge). The extension does contain such
states (counts per patch in `build_report.txt`). The reference implementation is
`stdg::eos::table::stability()`. Evaluators must deliver the 3-jet of `ψ` (m_F = 2), i.e. the outputs listed in T3 §12.3 including
`(c²)_ρ`, `(c²)_e`.

## 6. File syntax

UTF-8 text, LF line ends, fields separated by single spaces, numbers printed with `%.17g` (round-trip exact). Lines
beginning with `#` are comments, and empty or white-space-only lines are blank; both are covered by the checksum but carry
no data. Counts, degrees, sides, status and `source` are integers written in decimal without exponent; a reader rejects
any other spelling and any value outside the range given below.

```
STDG-EOS-TABLE 1                                   line 1, exact
sha256 <64 lowercase hex digits>                   line 2: SHA-256 of all bytes after the LF ending line 2
meta <key> <text…>                                 provenance (section 7), any number, before `candidate`
candidate A|B
potential s_rho_e|f_rho_T
R 461.526
order 3                                            r: extension order and blend flatness
weight 8 ω_0 … ω_7                                 W(t), Chebyshev coefficients
nphase 2                                           exactly 2
phase <name> <coord z|lnrho> <npatch>              name ∈ {liquid, vapour}, each exactly once; npatch ≥ 1
band <ζ⁻> <ζ⁺>                                     npatch − 1 lines, in chain order
patch <name> <source 1|2|3> <dens log|lin> <shear d|z>
u_affine <u0> <hu>
carried <κ>
dmax <dX> <du>
curve a <n+1> a_0 … a_n
curve w <n+1> w_0 … w_n
curve_ext a -1 <r+1> …                             α⁻
curve_ext a 1 <r+1> …                              α⁺
curve_ext w -1 <r+1> …                             β⁻
curve_ext w 1 <r+1> …                              β⁺
w_gate <β⁻_0 − Σ|β⁻_m|> <β⁺_0 − Σ|β⁺_m|>
piece <sx> <su> <n1> <n2>                          9 records, order (−1,−1), (−1,0), (−1,1), (0,−1), …, (1,1); 0 ≤ n ≤ 64;
<(n1+1)(n2+1) coefficients, row-major g[i·(n2+1)+j]>   the next line; i indexes λ_X, j indexes λ_u
errors <key> <value> …                             accuracy record of this patch (section 7)
end patch
…                                                  npatch patch blocks, in chain order
check <ρ> <z> <status> ψ ψ_ρ ψ_z ψ_ρρ ψ_ρz ψ_zz ψ_ρρρ ψ_ρρz ψ_ρzz ψ_zzz
                                                   conformance vectors of the phase (any number, ≥ 1)
end phase
…
end
```

The status of a check vector is the **geometric** status of sections 3 and 4 (the evaluator's sign conditions of
section 5 are not part of the stored function). `ρ` and `z` are finite. For an `invalid` check vector all ten values are
`nan`; for the others all ten are finite. Check vectors cover pure zones, blend zones, edge and corner extensions of every
patch, and invalid states.

## 7. Provenance and accuracy

`meta` keys (all required): `format_version`, `if97_release` (`IAPWS R7-97(2012)`), `if97_implementation` (path and
commit of the reference implementation), `generator` (`tools/eos_fit` and the last commit that changed it, `-dirty` if
modified), `command`, `created` (UTC), `python`, `numpy`, `scipy`, `sympy` (exact-arithmetic proofs of the blend weights),
`license` (`MIT`), `spec` (T3 file and commit), `sources` (IF97 equation of every patch and the bands), `domain_liquid`,
`domain_vapour`, `derivative_orders` (`fit: values only (order 0); verification: reference jets to order 3`),
`tolerances` (the T3 §7 rows), `degrees`, `geometry` (the build-time table-geometry and target choices: boundary
margins, boundary-curve degrees and fit window, declared extension lengths, the P10.3 `θ` and its realised values per
side, the region-3 temperature ranges, the g-row origin; D16: chosen constants are reported).

`errors` keys of a patch (maxima over the T3 §11.1 common verification set of the patch's claimed domain: interior,
edges and corners; candidate evaluated at the reference input `(ρ, e)`, (B) through its inner Newton started 1 K off):

| key | quantity |
|---|---|
| `npts` | number of verification states |
| `psi` | \|δs\| [J/(kg K)] (A) or \|δf\| [J/kg] (B) |
| `T` | \|δT\| [K] |
| `p_rel` | \|δp\|/(ρc²) |
| `c2_rel`, `cv_rel` | \|δc²\|/c², \|δc_v\|/c_v |
| `g` | \|δg\| [J/kg]; `g_tol` = \|δg\| / tol_g(T) (T3 §7, ≤ 1 required). `tol_g(T) = Δs(T) · 0.35 mK / 2` with `Δs` the regions-1/2 entropy of vaporisation and **`T` clamped at 623.15 K**: between 623.15 K and `T_c` the 623.15 K value is used. T3 §7 says "each state's own `T`"; read literally (region-3 Maxwell `Δs → 0` at `T_c`) the row cannot be met at 647.07–647.09 K (ratios up to 12 for R3V (B)). The clamp is a disclosed reading, listed on issue #63 with the 0.35 mK origin |
| `d3` | T3 ∇c² row: max(\|δ(ρ ∂_ρ c²)\|, \|δ(c_v T ∂_e c²)\|)/c² (provisional target 5e-2, reported, not gated) |
| `tail_X`, `tail_u` | largest coefficient of the last four degrees over the largest coefficient, per direction |
| `w_min` | minimum of `w` over `[−1, 1]` and the extension ranges (sampled) |
| `N` | degree of the patch (square) |
| `not_in_table` | verification states not `in_table` or rejected by the sign conditions (must be 0) |
| `meets` | 1 if every T3 §7 row (`T`, `p_rel`, `c2_rel`, `cv_rel`, `g_tol ≤ 1`) holds and `not_in_table = 0` |

The verification states lie in the single-equation zones of the claimed domain (T3 §7: the tolerances apply there).
Blend-zone deviations, extension sweeps and the convergence study are in `data/eos/build_report.txt` and
`data/eos/convergence_report.txt`.

**Reproducibility.** `python tools/eos_fit/build_tables.py --check` regenerates the tables and compares them with the
files byte for byte, except the checksum line and the `meta` lines `generator`, `created`, `command`, which differ
between runs. A full regeneration with the pinned versions (`tools/eos_fit/requirements.txt`) reproduces the files.

## 8. Validation by the reader

`stdg::eos::table::load()` rejects a file, naming the line, if any check below fails. Every acceptance test is an exact
condition or a rounding bound derived from the operation count (D16). Nothing is sampled and no threshold is hand-picked.
`u = ε/2` is the unit roundoff and `γ_k = k u / (1 − k u)` (Higham, *Accuracy and Stability of Numerical Algorithms*,
ch. 3).

* **Syntax.** The magic and version, the SHA-256, the record order and field counts, the required `meta` keys and finite
  numbers are checked. Integers are parsed exactly (`std::from_chars`) and range-checked: `order = 3`, `nphase = 2`,
  `1 ≤ npatch ≤` number of remaining records, `source ∈ {1,2,3}`, sides in `{−1,0,1}`, `0 ≤ n ≤ 64`, coefficient
  counts in `1…65`, status in `{0,1,2}`. The two phases are `liquid` and `vapour`, each exactly once, and patch names
  are unique within a phase. `hu ≠ 0` and `dX, du > 0`. The bands increase and are disjoint. `weight` equals the exact
  septic coefficients. Check vectors have finite `ρ, z`, are finite when not `invalid` and `nan` when `invalid`.
* **`w > 0` on `[−1, 1]`, certified.** On a dyadic subinterval `[m − h, m + h]`, `w ≥ w(m) − h Σ k²|w_k|`, since
  `|T_k'| ≤ k²` on `[−1, 1]`. `w(m)` is evaluated by the three-term recurrence with a running bound on its rounding
  error. An interval is accepted when the computed `w(m)` exceeds that bound plus `h Σ k²|w_k|`, both inflated by
  `1 + γ_3`. Otherwise it is bisected. The file is rejected if `w(m)` does not exceed its rounding bound at some
  centre, or if more than 2¹⁶ intervals would be needed. That cap limits work and is not a tolerance.
* **`w_ext > 0` (P10.3).** The reader recomputes `g = β_0 − Σ_{m≥1}|β_m|` and requires `g > γ_{r+2} (|β_0| + Σ|β_m|)`,
  so that the exact gate is positive. The recorded `w_gate` is informational.
* **Pieces are the linear image of `c`.** For every entry, the reader's value `Σ_ij L_X,ai c_ij L_u,bj` and the stored
  `g_ab` must agree within `2 γ_K B / (1 − γ_K) + 2 n λ`. Here `n = (n_X+1)(n_u+1)` is the number of terms,
  `K = n + 1 + 2 K_L`, `B = Σ_ij |L_X|_ai |c_ij| |L_u|_bj` with `|L|_mk = Σ_i |M_mi| |E_ik|`, and `λ` is the smallest
  normal number (underflow). One entry of `L = M E` carries at most `K_L = 5r + 2` roundings: `E_ik` has `2i ≤ 2r`, one
  division and one multiplication per factor; `M_mi` has `2r + 1`, from `(d_max/2)^i / i!` and the product with the
  exact dyadic; the product `M E` adds one and the sum over `i ≤ r` adds `r`. The bound therefore depends on degree and
  magnitude. A producer whose maps and products need no more roundings than these, as `tools/eos_fit` does
  (`numpy` `(L_X c) L_uᵀ`), passes for every degree up to 64 and every `d_max`. `test_eos_table` checks this at
  degree 64 with non-dyadic `d_max`. With `r = 3`, `K = n + 35`, for example `2γ_K ≈ (n + 35) ε`, or 204 ε for a
  degree-12 patch. The measured deviation of the shipped tables is 2–10 ε `B`.
* **Check vectors.** The reference evaluator must reproduce the status of every vector, and every non-`invalid`
  result must be finite. The deviation of the values is **recorded, not gated**, in `phase::replay_deviation`: per jet
  component, the maximum `|evaluate − stored|` over the vectors, relative to the largest stored magnitude of that
  component in the phase. The reader and the Python producer are two evaluators of the same function. Their
  difference is rounding amplified by the conditioning of the jet composition: each `ρ`-derivative order is amplified
  by about `1/w` in the thin liquid bands, where `w ≈ 0.006`. That difference depends on the compiler and on
  contraction, for example 4.8e-11 at `-O2` and 7.2e-11 with `-march=native -ffp-contract=fast` for table (A) liquid.
  A fixed gate would be a hand-picked constant. `test_eos_table` prints the recorded values.
