# Two-phase closures (`stdg::closures`, WP-CLOS)

This module implements the closures of theory chapter T9 (PR #120): wall boiling, two-phase wall friction, interphase heat and mass transfer, and interfacial drag. Issue #92 tracks the work. The closures are what gate M2 needs for the boiling secondary of the steam generator.

They are written as **pointwise kernels**. At one collocation node, each kernel is a function of:
- the two phase points (liquid k = 0, vapour k = 1), given as properties;
- the saturation point of the pair;
- the wall surface temperature T_w.

Every kernel is templated on the scalar: `real`, `std::complex<real>` for the complex-step checks, or `dual<n>` for exact Jacobian columns. The derivatives with respect to the BN state follow from the EOS that produced the properties, by the chain rule that the dual numbers carry. The kernels make no EOS call themselves.

The kernels do not depend on the slab integration of WP-L3. The slab hookup is a follow-up (end of this document).

Headers (all in `include/stdg/closures/`; `closures.hpp` includes everything except the IF97 pair):

| Header | Contents |
|---|---|
| `scalar.hpp` | Scalar helpers shared with `stdg::heat` (`s_pow`, `s_exp`, `s_abs`, …), the positive part `pos`, and `lift2` (a value with known partials, carried into real, complex or dual) |
| `properties.hpp` | `phase_point`, `saturation_point`, the surface tension of water (IAPWS R1-76), the `GibbsPhase` concept, the stiffened-gas pair in (p, T), the two-pressure saturation temperature (`solve_saturation`, `saturation`) |
| `if97_pair.hpp` | IF97 region 1 / region 2 as a `GibbsPhase` pair; `if97_saturation`; `if97_phase_point` (IF97 with the full R15-11 conductivity); `m2_vapour_prandtl_range` (links `stdg_if97`) |
| `wall.hpp` | Boiling laws, wall weights, onset scale and saturation cap, `convective_htc` (#118's `heat::nusselt` at the phase velocity), the wall heat partition into `heat::WallFlux`, and two-phase wall friction |
| `interphase.hpp` | Drift velocities and the drag coefficient, conductances to the interface, the T2 rates of T9 Prop. 5.4, the interface velocity and the mass-transfer affinity |
| `sources.hpp` | `closure_options` (every run-time choice), `u31_secondary_side_nusselt()` (ADR 0073), `closure_set` (options validated once, monotonicity checks, `report()`), `channel`, `d30_items()`, `admissibility` (D19), and `evaluate`, which returns all the closures at a node as per-phase source rows |

## The closure set at a node (`evaluate`)

`evaluate(l, v, sat, Tw, channel, closure_set)` returns `closure_result` with the following. It does not throw (ADR 0052 §5, ADR 0074 §2): the options were validated when the `closure_set` was constructed, outside a frame, and an inadmissible input returns the status `invalid` (below).

**Rows per unit volume** (mass, momentum, energy) for each phase. The BN slab multiplies them by A.
- **Wall heat** (T9 Def. 3.3): a_w q″_1 goes to the liquid energy and a_w q″_2 to the vapour energy.
- **Wall evaporation W** (Def. 2.3): Γ_w = a_w q″_e / (h_2s − h_1).
  - Liquid: −Γ_w, −Γ_w u_1, −Γ_w (h_1 + u_1²/2).
  - Vapour: +Γ_w, +Γ_w u_1, +Γ_w (h_2s + u_1²/2).
  - The vapour is created at the saturation enthalpy of its own pressure, with the two-pressure T_s, and with the liquid velocity.
- **Wall friction** (Def. 4.1): τ^w_k in each momentum row.
- **Drag**, process U₁₂ of T2 with K^U = C_i |u_r| (Def. 5.1).
  - Liquid momentum: f = C_i |u_r| u_r.
  - Liquid energy: V f, with V = (T_2 u_1 + T_1 u_2)/(T_1 + T_2).
  - The vapour gets the opposite of both.
- **Interphase heat**, process T₁₂: Q = K^T (T_2 − T_1), added to the liquid energy.
- **Interphase mass**, process G₁₂: Γ₁₂ = ν X^G, the mass into the liquid. It carries momentum U Γ₁₂ and energy (e^I + U²/2) Γ₁₂, with e^I = ω h_1s + (1 − ω) h_2s (Prop. 5.4).

**Also returned:**
- the three wall channels `wall.flux` (`to_liquid`, `to_vapour`, `to_evaporation`, in W/m², with their T_w derivatives), together with h_c1, h_c2, w_1, w_2, δ, ψ and q″_nb;
- Γ_w, Γ₁₂, τ^w_k, C_i, f, Q, the conductances H_1 and H_2, and the T2 rates (K^T, ν, ω, e^I);
- the entropy production of friction and of the interphase processes, a sum of rate × affinity terms;
- the admissibility status.

The production of the wall terms needs the entropy flux into the wall. It is covered by T9 Prop. 2.4 and 3.4 and checked in `t9_entropy.py`; it is not recomputed here.

**Balances.** These are exact identities of the rows, tested to rounding (`balances_and_production`):
- the mixture mass is conserved;
- the mixture momentum changes only by wall friction;
- the mixture energy gains exactly a_w (q″_1 + q″_2 + q″_e).

### Map to the T9 reference functions (T9 §9, item 1)

| `t9_common.py` | C++ |
|---|---|
| `wall_weights` | `wall_weights(alpha1, alpha2, alpha_dry)` |
| `h_conv` | `convective_htc(phase, D_h, NusseltOptions)` (#118's `heat::nusselt`, not the stand-in `nu_wall`) |
| `NB_LAWS`, `q_nb` | `nucleate_coefficients(law, p)` → (ln B, m); `nucleate_flux(c, dT)` |
| `onset_superheat` | `onset_superheat(onset_model::davis_anderson, θ, σ, T_s, h_c1, λ_1, h_fg, ρ_2)` (θ = 90° gives the T9 form) |
| `soft_plus` | `soft_plus(x, δ)` |
| `wall_heat` | `wall_heat_partition(...)` → `heat::WallFlux` |
| `wall_friction` | `wall_friction(phase, D_h, Φ, roughness, friction_options)` |
| `drag_coeff` | `drift(model, ρ_1, ρ_2, σ, D_h)` and `drag_coefficient(α_1, α_2, ρ_1, ρ_2, drift)` |
| `interphase_conductances` | `interphase_conductances(interphase_nusselt, l, v, σ, c_d)` |
| `t2_rates_from_conductances` | `rates_from_conductances(H, sat)` |
| `xg_affinity` | `mass_transfer_affinity(l, v, e^I)` with `interface_velocity(l, v)` |
| `ts2` | `solve_saturation` / `saturation(L, V, p_1, p_2, T0)` / `if97_saturation(p_1, p_2)` |

### Saturation point (T9 Def. 2.2, §9 item 2)

T_s(p_1, p_2) is computed by Newton's method on g_1(p_1, T) = g_2(p_2, T), for any two phases with a Gibbs function (`GibbsPhase`). The iteration stops when a step no longer decreases in magnitude, so there is no tolerance (D16).

The derivatives come from the implicit function theorem:
- dT_s/dp_1 = −v_1s/(s_2s − s_1s) and dT_s/dp_2 = v_2s/(s_2s − s_1s);
- h_1s = h_1(p_1, T_s), with dh_1s/dp_1 = (∂h_1/∂p)_T + c_p1 dT_s/dp_1 and dh_1s/dp_2 = c_p1 dT_s/dp_2; h_2s likewise;
- σ = σ(T_s).

All of these are lifted into the scalar type (`lift2`). They are checked against central differences of re-solved problems, for the IF97 pair and for an analytic stiffened-gas pair (`saturation_derivatives`). T9's printed values are reproduced: dT_s/dp_1 = −4.9986 × 10⁻⁷ K/Pa and dT_s/dp_2 = 1.0227 × 10⁻⁵ K/Pa at 6.895 MPa / +0.5 bar.

T9 §9 item 2 asks for the saturation pair of the runtime EOS, so that Prop. 2.4 holds exactly. That needs g(p, T) of surrogate A, which is part of the slab hookup. Until then the IF97 pair is the reference, and the closures take the saturation point as an input.

## Run-time choices (`closure_options`, `closure_set`)

T9 §9 item 4 requires every choice to be recorded in the output; `closure_set::report()` prints all of them. The enumerated choices and the contact angle have **no default** (D32 style). `closure_set`'s constructor calls `validate()`, which throws if one is not named or a constant is out of range; this happens once, outside a frame (ADR 0074 §2).

| Option | Values | M2 value |
|---|---|---|
| `law` | `gorenflo`, `thom`, `jens_lottes` | Gorenflo (D36). Results are also reported with Thom, printed with `not read` in the column head; Thom may not be the law of M1 or M2 while `not read` (ADR 0076). Jens–Lottes is not admissible for the gate |
| `nusselt` | #118's `heat::NusseltOptions` (correlation, exponent, Nu_lam, transition); no default | `u31_secondary_side_nusselt()`: Dittus–Boelter n = 0.4, multiplier 1, Nu_lam = 48/11, bounds 2300 and 10⁴, for both phase channels. This is U31 as extended by D73 (ADR 0073). Gnielinski is the sensitivity case on all surfaces together. No pitch-to-diameter factor |
| `onset` | `davis_anderson` | read as printed in OSTI 1259849 eq. (17) (T9 §7.5) |
| `contact_angle_deg` | 0 ≤ θ < 180°; no default | 90°, an assumption stated in the gate report (ADR 0074 §1). δ carries the factor (1 + cos θ), which is exactly 1 at 90° |
| `interphase` | `ranz_marshall_power_mean` | limits read as printed in INL/EXT-17-41653 eqs. (141), (144) (T9 §7.5) |
| `drift` | `bundle_bestion`, `pipe_ishii` | bundle |
| `phi` | Φ ≥ 0 | 1 (D36; assumption U33, range 1 to 2) |
| `friction` | `churchill_colebrook`, `churchill_1977` | `churchill_colebrook`, the default (D33, ADR 0074 §4) |
| `liquid_prandtl`, `vapour_prandtl` | Prandtl ranges of the monotonicity check, one per phase channel | liquid: #118's 0.7–14. Vapour: no default; `m2_vapour_prandtl_range()` gives 1.039–2.473 |
| `roughness`, `film_thickness` (δ_c = 25 µm), `c_d` (= 2), `gravity`, `alpha_min` | constants with T9 values | reported |

**Monotonicity over the vapour Prandtl range (ADR 0073 §5).** The constructor of `closure_set` runs #118's `heat::check_nusselt` twice: once over the liquid range and once over the vapour range. The vapour range is computed from IF97 region 2 and `stdg::eos::transport`, with the full R15-11 conductivity, over 1–15 MPa from saturation to 30 K superheat (T9 §9); it is not taken from the liquid default. The constructor throws if Nu decreases with Re over either range. The result is kept (`liquid_monotonicity()`, `vapour_monotonicity()`) and printed by `report()`. For the M2 options it reports:
- liquid Pr 0.7–14: margin 5.39, minimum slope 0;
- vapour Pr 1.039–2.473: margin 7.058, minimum slope 0.

## Smoothness (T9 (R-S))

| Branch point | Why C¹ | Test |
|---|---|---|
| T_w = T_s (onset of boiling) | q″_nb = B x₊^m with m ≥ 2 (Gorenflo m ≥ 2.61 on 1–15 MPa); ψ_δ is C¹ with Lipschitz constant 2/δ | `c1_at_boiling_onset`, all three laws |
| u_k = 0 | friction is analytic, since φ = f Re = 64 exactly at small Re (WP-FRIC); h_c is C¹ because dNu/dRe(0) = 0 (#118's Nu is constant below `re_laminar`; review of #120, B3(a)); the drag \|u_r\| u_r is C¹ | `c1_at_zero_velocity`, `laminar_limits_at_rest` |
| u_r = 0 (interphase Nu) | Nu_ext depends on Re², so it is analytic in the slip | `interphase_conductances_even_in_slip` |
| Re = `re_laminar`, `re_turbulent` | #118's septic smoothstep (C³) | `c1_at_nusselt_band_edges` |
| α_k → 0 | rational weights (w_1 = α_1/(α_1 + α_dry)) | `vanishing_phase_bounded_per_alpha` |

**The C¹ test.** The test computes the exact derivative of all 12 outputs on both sides of the branch point b:
1. On each side separately, the Lipschitz constant L of the derivative is the largest difference quotient between consecutive points b ± h₀ 2⁻ᵏ, k = 0..30.
2. The one-sided derivatives at b ± h must then differ by at most L·2h, plus the rounding of the two derivatives, for h = 10⁻², 10⁻⁴, 10⁻⁶ h₀.

A jump in the derivative fails this test for small h. The negative controls show it: the clipped weight min(1, α_1/α_dry) and x₊ give ratios of 7 × 10¹³, while the rational w_1 passes (`c1_check_negative_controls`).

**Vanishing phase (R-V).** Every sink of phase k, divided by α_k, stays bounded from α_k = 10⁻² down to 10⁻¹⁰ and at α_min = u^{1/3}. The largest growth is 2.828999948, below the exact limit 1 + 10⁻²/α_dry = 2.829 of w_1/α_1. This is the acceptance criterion of #92 at the residual volume fraction.

## Admissibility (D19, ADR 0074 §2)

The closures return the shared status type of ADR 0019 §2, `euler::eos_status` (`in_table`, `extended`, `invalid`), in `closure_status::status`; there is no new enum. `admissibility()` decides on the real parts of the inputs and does not throw. With an `invalid` status, `evaluate` returns no values, and the residual is then `inadmissible`, a recoverable failure (ADR 0019 §1).

| Status | Condition |
|---|---|
| `invalid` | Exactly where an evaluated formula is undefined or an input is not finite. Each condition is a non-positive argument of a root, power or logarithm, a zero or negative denominator, or a pole:<br>• a non-finite input (any of the 25 inputs, or the channel);<br>• α_k, ρ_k, T_k, μ_k, λ_k, c_p,k ≤ 0; T_w ≤ 0; T_s ≤ 0 or σ ≤ 0;<br>• ρ_1 ≤ ρ_2; h_fg ≤ 0; h_2s − h_1 ≤ 0 (the denominator of Γ_w, and the assumption of Prop. 2.4);<br>• D_h ≤ 0, a_w < 0;<br>• a Reynolds number that overflows;<br>• a non-finite result: any returned value (a source row, a wall flux, Γ_w, Γ₁₂, τ_w, the drag, Q, H, the T2 rates or the production) whose real part is not finite, because a finite input overflowed or underflowed an intermediate (`reason` "non-finite result");<br>• only when Gorenflo is the selected law, p_2 ∉ (0, p_c) (the pole of F_P).<br>A condition applies only to the laws that are selected. |
| `extended` | A printed data range of the selected law is exceeded. The value is still returned. Only Jens–Lottes has such a range: 85–2500 psia (ANL-4627), checked while T_w > T_s. Gorenflo has no printed pressure range in the source that was read (NUREG/IA-0522), and none is invented. Thom's source and the Dittus–Boelter source (U31) have not been read |
| reported only | p_2 outside 1–15 MPa, the range of the T9 checks; T_w < T_s with α_2 > α_min, i.e. wall condensation, which is not modelled (T9 §10 item 7: convection only); the number of phases below α_min |

No threshold is chosen anywhere. `evaluate_never_throws` sets each of the 25 inputs in turn to NaN, ±∞, 0, −1 and the extreme finite values 10³⁰⁰, 10¹⁵⁰, 10¹⁰⁰, 10³⁰, 10²⁰, 10¹⁰, 10⁻³⁰, 10⁻¹⁵⁰ and 10⁻³⁰⁰, for all three laws, and also tries degenerate and extreme channels. That is 1074 calls: 566 are `invalid` (150 of them "non-finite result"), none throws, every non-finite input gives `invalid`, and every returned value is finite whenever the status is not `invalid`. With the non-finite-result check removed, 150 calls return a non-finite value with an admissible status and the test fails.

## Sources (D30, from T9 §7.5)

`d30_items()` returns this table for the gate report. Statuses are taken from T9 §7.5 at PR #120 head `e1a0bac` (ADR 0074 §1). Two equations still need the reviewer of #120 to open the document and confirm them (ADR 0076 §3): OSTI 1259849 eq. (17), and INL/EXT-17-41653 eqs. (141) and (144). If an equation cannot be confirmed, its item returns to `not read`.

| Item | Source | Read | On a gate path |
|---|---|---|---|
| Gorenflo (T9-D3) | as printed in NUREG/IA-0522 eqs. (3.18)–(3.23) (D36) | yes | M2 |
| **Single-phase Nu: Dittus–Boelter (n = 0.4 on the secondary side, U31/D73), Nu_lam = 48/11, bounds 2300 and 10⁴** | not read. This is the item of D30 §3 owned by WP-HS (#118); one reading covers every surface (ADR 0073 §6) | **no** | **M1 and M2: open gate item.** Both gate reports list it until it is read, and neither gate closes before then |
| Thom | not read | `not read` | none (ADR 0076). A comparison column labelled `not read`; reading a source is a task for #142 |
| Jens–Lottes | ANL-4627 | yes | none (not admissible for M2, D36) |
| Davis–Anderson δ of ψ_δ (T9-D4), with (1 + cos θ) and θ a named input | as printed in Forrest et al., OSTI 1259849, eq. (17) | yes (secondary) | M2 |
| Nu_ext limits 2 and 0.6 Re^{1/2} Pr^{1/3}, d = 2ℓ_La (T9-D6) | as printed in INL/EXT-17-41653 eqs. (141), (144); Ranz–Marshall not read | yes (secondary) | M2 |
| power-4 mean of the Nu_ext limits | construction of T9 (Def. 5.3) | — | M2 |
| Nu_int = 2π²/3 | derived (T9 Remark 5.3a; below) | — | M2 |
| δ_c = 25 µm | NUREG/IA-0522 §5 (TRACE annular-film breakdown; T9 uses it for the wall weights); a chosen constant | yes | M2 |
| Bestion V_gj = 0.188 √(g D_h Δρ/ρ_2) | as printed in INL/EXT-17-41653 eq. (77); Bestion (1990) not read | yes | M2 |
| Ishii drift velocities | ANL-77-47 | yes | M2 |
| Surface tension | IAPWS R1-76(2014): σ = B τ^μ (1 + bτ), B = 235.8 mN/m, b = −0.625, μ = 1.256, T_c = 647.096 K. Read in the release PDF (iapws.org, SHA-256 `77d07ae4c6d473806b73f982d4c031b927db02a5718bd3c25cd7a03c3321587d`); Table 1, column 4 is reproduced to its rounding | yes | M2 |
| Friction factor of T9-D7 | `churchill_colebrook` (D33; WP-FRIC) | yes | M2 |
| c_d = 2 | chosen constant of T9-D6, reported (D16) | — | M2 |

**Nu_int = 2π²/3 (derivation).** Consider conduction inside a sphere of radius R whose surface is held at a fixed temperature. At long times the excess temperature is the first eigenmode, θ ∝ sin(πr/R)/r · e^{−π²κt/R²}, so the mean excess decays as dθ̄/dt = −(π²κ/R²) θ̄. The energy balance ρc_p (4/3)πR³ dθ̄/dt = −h 4πR² θ̄ then gives h = π²k/(3R). With the diameter as the length, Nu = h·2R/k = 2π²/3.

## Tests (`tests/closures/`, label `closures`)

| Test | What |
|---|---|
| `test_closures_reference` | **Formula level.** Identical inputs go into the C++ kernels and into `t9_common.py`; the values are printed by `tools/closures/t9_reference.py` from #120 at e1a0bac. This covers the boiling laws (B, m, q) at 1, 6.895 and 15 MPa, the weights, δ, q″_1, q″_2, q″_e, τ^w_k (`churchill_colebrook`, the default, as in the reference since ADR 0075), C_i (bundle and pipe), H_1, H_2, K^T, ν and ω. The agreement is ≤ 4.1 × 10⁻¹⁵ relative, against a bound of 2⁸ u.<br>**Re-derived T9 figures.** Each is matched to the rounding of the printed value: the T9-D3 table of boiling coefficients (19.8 … 49.2 kW/m²K); the minimum Gorenflo exponent, 2.61; Gorenflo's reference point, 5586.7 W/m²K; Jens–Lottes, 9.209 K; T_s = 557.96 K; the Def. 2.2 derivatives; the onset superheats with the full conductivity (0.358, 0.580, 0.876 K) and the Gorenflo flux there; δ = 0.035 K in the bundle (T9: 0.03–0.04 K); the §4 table (void and φ²_lo for x = 0.02–0.3) with the default `churchill_colebrook` (ADR 0074 §4); the phase-velocity enhancement of §3.2; and IAPWS R1-76 Table 1. |
| `test_closures_sg` | The evaporator resistance budget of T9 §7.2 and D36 at the SG design state, asserted with the full R15-11 conductivity (ADR 0075). The λ₀λ₁ set is printed for the record. Consistency with #118: `convective_htc` equals `heat::LiquidConvection::htc` bit for bit, derivatives included, and dh_c/d(ρu) = 0 at rest. |
| `test_closures_jacobian` | `evaluate` with dual numbers in all 25 inputs, against the complex step. Ten states: subcooled and saturated boiling, every law, both drift models, two pressures, a wall below T_s, countercurrent laminar liquid, trace phases at 10⁻⁶, Churchill 1977 with Φ = 1.7 and roughness. Worst difference 4.2 × 10⁻¹², against a bound of 10⁵ u relative to the row scale (the tests/bn convention). The saturation derivatives are checked against differences, and the T_w derivatives against the analytic form of Def. 3.3. |
| `test_closures_smoothness` | The C¹ checks above and the negative controls; vanishing phase; mixture balances (worst residual 0.09 of 16 u × scale, 400 random states); entropy production ≥ 0 (minimum 8.2 × 10⁻⁵ W/(m³K)); admissibility; options must be named, including the contact angle, the vapour Prandtl range and the Nusselt correlation; the vapour monotonicity check; D30: one open gate item (the single-phase correlation, M1 and M2), and Thom on no path; `evaluate_never_throws`. |

### Fouling residual at the SG design state (T9-D3, D36)

Values in 10⁻⁶ m²K/W, referred to the outer tube surface, with the inputs of `t9_sg_budget.py`. All conductivities are the full R15-11 values (ADR 0075). T9 rounds each figure once, and its sums are formed from unrounded terms. The test asserts the figures to half a unit of the last printed digit.

| | C++ | T9 §7.2 (e1a0bac) |
|---|---|---|
| primary film (Dittus–Boelter n = 0.3), tube wall (k = 17.3 W/mK), 1/F12 | 32.740, 65.400, 132.608 | 32.74, 65.40, 132.6 |
| Gnielinski − Dittus–Boelter primary film | +1.966 | +1.97 |
| boiling side: Gorenflo / Thom / Jens–Lottes | 23.522 / 23.365 / 32.572 | 23.52 / 23.36 / 32.57 |
| fouling residual: Gorenflo / Thom / Jens–Lottes | +10.947 / +11.104 / +1.896 | +10.95 / +11.10 / +1.90 |
| U without fouling [kW/m²K] | 8.220 / 8.230 / 7.650 | 8.22 / 8.23 / 7.65 |
| Gorenflo: Gnielinski tube side; also k − 5 % | +8.980; +5.538 | +8.98; +5.54 |
| Jens–Lottes: same cases | −0.070; −3.512 | −0.07; −3.51 |
| Thom: same cases (printed, not asserted) | +9.137; +5.695 | +9.14; +5.70 |

D36 is read with these figures, and its ruling stands. Gorenflo is positive in all three cases, and Jens–Lottes is negative in the two sensitivity cases. No sign differs from the figures without λ₂, which the test still prints: +10.66, +8.83 and +5.39 for Gorenflo; +1.60, −0.23 and −3.67 for Jens–Lottes.

## Cost (ruling of D52 on #92, ADR 0074 §5)

`benchmarks/closures/bench_closures` measures `evaluate` with the M2 options at four SG states: subcooled boiling, saturated boiling, high void, and a wall below saturation. Each figure is the median of 15 samples of 2000 repetitions. Measured on a 4-CPU Intel Xeon at 2.1 GHz, g++-13, RelWithDebInfo (-O2), one thread:

| scalar | ns per call | ratio to `real` |
|---|---|---|
| `real` (values) | 1743 | 1.00 |
| `dual<1>` (values and d/dT_w) | 3156 | 1.81 |
| `dual<25>` (values and the full first derivative in all 25 inputs) | 18035 | 10.35 |

The cost per derivative evaluation is (t(`dual<25>`) − t(`real`))/25 = 652 ns. Constructing the `closure_set` takes 1.4 ms: option validation plus the two monotonicity checks, done once, outside a frame.

The closure set has no implicit equation of its own. Its one loop is in WP-FRIC's `churchill_colebrook`: a monotone Newton iteration for the Colebrook root, with a counted bound of 200 that quadratic convergence never reaches, run once per phase. The saturation point is an input, so the iteration for T_s(p_1, p_2) is outside `evaluate` (ADR 0074 §3; see the follow-ups).

## Rulings applied (#92, ADRs 0073–0075)

1. **Secondary-side correlation (ADR 0073).** `u31_secondary_side_nusselt()` is a named option, not a default. Both phase channels use it, and the monotonicity check runs over the vapour Prandtl range computed from IF97.
2. **Sources (ADR 0074 §1).** Statuses are taken from T9 §7.5, and θ is a named input.
3. **Admissibility (ADR 0074 §2).** The shared status type is used; `invalid` is returned only where a formula is undefined; `extended` still returns a value; `evaluate` never throws.
4. **Friction (ADR 0074 §4).** `churchill_colebrook` stays the default, and the §4 table is reproduced with it.
5. **λ₂ (ADR 0075).** The full-conductivity figures are asserted.

## Follow-ups (declared, not in this work package)

1. **Slab hookup (with WP-L3):**
   - the BN `SystemLaw` source hook calls `evaluate` at each padded time node;
   - phase points come from the per-phase surrogate EOS, together with `stdg::eos::transport`, with their dual parts;
   - the saturation pair of the runtime surrogate (T9 §9 item 2): a `GibbsPhase` for surrogate A;
   - D17 magnitudes for the closure rows.

   `claude/wp-l3` was not pushed when this work package was done.
   - The saturation pair at the hookup is ruled in ADR 0074 §3. The kernels take the saturation point with its derivatives as an input. At the hookup, T_s(p_1, p_2) is one of two options:
     - a Newton iteration on g_1 = g_2 with a counted bound, started from the one-pressure saturation line, returning `invalid` at the bound and reporting its iteration counts;
     - a bivariate Chebyshev surrogate built offline, with its error (D15, D53).

     The hookup's design brief reports the cost and error of both and proposes one.
2. **WP-HSI:** a `heat::SurfaceClosure` that wraps the wall part of `evaluate`, with `num_inputs` in the layout of the BN `FluidPort`.
3. **The acceptance case of #92:** a boiling heated channel at SG conditions that reaches a steady state, with the outlet quality equal to the energy-balance value. This needs the slab.
4. **T9 §9 item 5:** the entropy sign of the wall groups (Prop. 2.4 and 3.4) on random metastable states. That needs IF97 metastable states and s_{2s}; it stays in `t9_entropy.py` until the slab hookup has the surrogate pair.
