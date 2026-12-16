# EOS surrogate table format, version 1

Status: **normative** for the runtime evaluators L2-B (candidate (A), `s(ρ,e)`, branch `claude/l2-eos-a-srhoe`) and
L2-C (candidate (B), `f(ρ,T)`, branch `claude/l2-eos-b-frhot`).
Producer: `tools/eos_fit` (WP L2-A, issue #56). Reader, validation and a reference evaluator of the stored function:
`include/stdg/eos/table/table.hpp`.
Theory: T3 (`docs/theory/T3-if97-surrogates.md` on `claude/t3-if97-surrogates`, revision `36b0c6b`): D2.5 (domains),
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

`a(u) = Σ_k a_k T_k(u)`, `w(u) = Σ_k w_k T_k(u)` (band centre and half-width) are stored on `u ∈ [−1, 1]`; the producer
guarantees `w > 0` there.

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
  producer halves `du` until `β^±_0 − Σ_{m≥1}|β^±_m| ≥ ½ w(±1)` (T3 P10.3), so `w > 0` on the whole declared range: no
  pole. The values of the left-hand side are recorded (`w_gate`).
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
* `r = 3` (m_F = 2, ruling D-4): the potential is `C³` across every edge and corner.

**Geometric status of a patch evaluation.**

| status | condition |
|---|---|
| `in_table` (0) | `|X| ≤ 1` and `|u| ≤ 1` |
| `extended` (1) | not `in_table`, `|X| ≤ 1 + dX`, `|u| ≤ 1 + du` |
| `invalid` (2) | otherwise, or non-finite input, or `ρ ≤ 0` |

`u` is computed first; if `|u| > 1 + du` the band curves are not evaluated and the result is `invalid`.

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
margins (D16). Evaluators must deliver the 3-jet of `ψ` (m_F = 2), i.e. the outputs listed in T3 §12.3 including
`(c²)_ρ`, `(c²)_e`.

## 6. File syntax

UTF-8 text, LF line ends, fields separated by single spaces, numbers printed with `%.17g` (round-trip exact). Lines
beginning with `#` are comments; they are covered by the checksum but carry no data.

```
STDG-EOS-TABLE 1                                   line 1, exact
sha256 <64 lowercase hex digits>                   line 2: SHA-256 of all bytes after the LF ending line 2
meta <key> <text…>                                 provenance (section 7), any number, before `candidate`
candidate A|B
potential s_rho_e|f_rho_T
R 461.526
order 3                                            r: extension order and blend flatness
weight 8 ω_0 … ω_7                                 W(t), Chebyshev coefficients
nphase 2
phase <name> <coord z|lnrho> <npatch>              name ∈ {liquid, vapour}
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
piece <sx> <su> <n1> <n2>                          9 records, order (−1,−1), (−1,0), (−1,1), (0,−1), …, (1,1);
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
section 5 are not part of the stored function). For an `invalid` check vector all ten values are `nan`. Check vectors
cover pure zones, blend zones, edge and corner extensions of every patch, and invalid states.

## 7. Provenance and accuracy

`meta` keys (all required): `format_version`, `if97_release` (`IAPWS R7-97(2012)`), `if97_implementation` (path and
commit of the reference implementation), `generator` (`tools/eos_fit` and its commit, `-dirty` if modified),
`command`, `created` (UTC), `python`, `numpy`, `scipy`, `license` (`MIT`), `spec` (T3 revision), `sources` (IF97
equation of every patch and the bands), `domain_liquid`, `domain_vapour`, `derivative_orders`
(`fit: values only (order 0); verification: reference jets to order 3`), `tolerances` (the T3 §7 rows),
`degrees`.

`errors` keys of a patch (maxima over the T3 §11.1 common verification set of the patch's claimed domain: interior,
edges and corners; candidate evaluated at the reference input `(ρ, e)`, (B) through its inner Newton started 1 K off):

| key | quantity |
|---|---|
| `npts` | number of verification states |
| `psi` | \|δs\| [J/(kg K)] (A) or \|δf\| [J/kg] (B) |
| `T` | \|δT\| [K] |
| `p_rel` | \|δp\|/(ρc²) |
| `c2_rel`, `cv_rel` | \|δc²\|/c², \|δc_v\|/c_v |
| `g` | \|δg\| [J/kg]; `g_tol` = \|δg\| / tol_g(T) (T3 §7, ≤ 1 required) |
| `d3` | T3 ∇c² row: max(\|δ(ρ ∂_ρ c²)\|, \|δ(c_v T ∂_e c²)\|)/c² (provisional target 5e-2, reported, not gated) |
| `tail_X`, `tail_u` | largest coefficient of the last four degrees over the largest coefficient, per direction |
| `w_min` | minimum of `w` over `[−1, 1]` and the extension ranges (sampled) |
| `N` | degree of the patch (square) |
| `not_in_table` | verification states not `in_table` or rejected by the sign conditions (must be 0) |
| `meets` | 1 if every T3 §7 row (`T`, `p_rel`, `c2_rel`, `cv_rel`, `g_tol ≤ 1`) holds and `not_in_table = 0` |

The verification states lie in the single-equation zones of the claimed domain (T3 §7: the tolerances apply there).
Blend-zone deviations, extension sweeps and the convergence study are in `data/eos/build_report.txt` and
`data/eos/convergence_report.txt`.

**Reproducibility.** `python tools/eos_fit/build_tables.py --check` regenerates the tables and compares every stored
coefficient with the files (the `meta` lines `generator`, `created`, `command` naturally differ between runs).

## 8. Validation by the reader

`stdg::eos::table::load()` rejects a file, naming the line, if any of these fails: magic and version; SHA-256; record
syntax and order; required `meta` keys; finite numbers; `hu ≠ 0`, `dX, du > 0`; `w > 0` sampled on `[−1, 1]` and the
recorded `w_gate` values positive and equal to the stored `β`; `weight` equal to the exact septic coefficients;
bands increasing and disjoint; every piece equal to the recomputed linear image of `c` within the rounding bound
`10³ ε Σ|L_X,ai c_ij L_u,bj|` (both sides sum the same products in a different order); every
`check` vector reproduced by the reference evaluator (relative `1e-10` of the largest magnitude of that derivative
order among the vectors of the phase, and identical status).
