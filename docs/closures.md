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
| `if97_pair.hpp` | IF97 region 1 / region 2 as a `GibbsPhase` pair; `if97_saturation` (links `stdg_if97`) |
| `wall.hpp` | Boiling laws, wall weights, onset scale and saturation cap, `convective_htc` (#118's `heat::nusselt` at the phase velocity), the wall heat partition into `heat::WallFlux`, and two-phase wall friction |
| `interphase.hpp` | Drift velocities and the drag coefficient, conductances to the interface, the T2 rates of T9 Prop. 5.4, the interface velocity and the mass-transfer affinity |
| `sources.hpp` | `closure_options` (every run-time choice, `report()`), `channel`, `d30_items()`, `admissibility` (D19), and `evaluate`, which returns all the closures at a node as per-phase source rows |

## The closure set at a node (`evaluate`)

`evaluate(l, v, sat, Tw, channel, options)` returns `closure_result` with the following.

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
| `onset_superheat` | `onset_superheat(onset_model::davis_anderson, σ, T_s, h_c1, λ_1, h_fg, ρ_2)` |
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

## Run-time choices (`closure_options`)

T9 §9 item 4 requires every choice to be recorded in the output; `report()` prints all of them. The enumerated choices have **no default** (D32 style), and `validate()` throws if one is not named.

| Option | Values | M2 value |
|---|---|---|
| `law` | `gorenflo`, `thom`, `jens_lottes` | Gorenflo (D36); results are also reported with Thom; Jens–Lottes is not admissible for the gate |
| `nusselt` | #118's `heat::NusseltOptions` (correlation, exponent, Nu_lam, transition) | **decision requested** (#92): Dittus–Boelter n = 0.4 on the secondary side, the form T9's budget assumes |
| `onset` | `davis_anderson` | D30 blocker (below) |
| `interphase` | `ranz_marshall_power_mean` | D30 blocker (below) |
| `drift` | `bundle_bestion`, `pipe_ishii` | bundle |
| `phi` | Φ ≥ 0 | 1 (D36; assumption U33, range 1 to 2) |
| `friction` | `churchill_colebrook`, `churchill_1977` | `churchill_colebrook` (D33) |
| `roughness`, `film_thickness` (δ_c = 25 µm), `c_d` (= 2), `gravity`, `alpha_min` | constants with T9 values | reported |

The monotonicity check of the Nusselt function uses #118's default Prandtl range, 0.7–14. Over 1–15 MPa, saturated steam has Pr = 1.17–3.03, and steam 50 K superheated has Pr = 1.01–1.37 (IF97 with the IAPWS transport properties). The #118 range therefore covers the vapour channel as well (review of #120, B3(b)).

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

## Admissibility (D19)

`admissibility()` decides on the real parts of the inputs. With an `invalid` status, `evaluate` returns no values.

| Status | Condition |
|---|---|
| `invalid` (exact conditions) | non-finite input; α_k, ρ_k, T_k, μ_k, λ_k, c_p,k ≤ 0; T_w ≤ 0; T_s ≤ 0 or σ ≤ 0; ρ_1 ≤ ρ_2; h_fg ≤ 0; h_2s − h_1 ≤ 0 (the denominator of Γ_w and the assumption of Prop. 2.4); Gorenflo with p_2 ∉ (0, p_c) (the pole of F_P) |
| `extended` (admissible, counted and reported) | the active boiling law is used outside the data range printed in its source: Jens–Lottes outside 85–2500 psia while T_w > T_s. Gorenflo's pressure range is not given by the NUREG, and Thom's source was not read, so neither has a flag |
| reported only | p_2 outside 1–15 MPa, the range of the T9 checks; T_w < T_s with α_2 > α_min, i.e. wall condensation, which is not modelled (T9 §10 item 7: convection only); the number of phases below α_min |

No threshold is chosen. The 1–15 MPa range and the Jens–Lottes range are printed in T9 and in ANL-4627 respectively. The proposal is on #92 for confirmation.

## Sources (D30)

`d30_items()` returns this table for the gate report.

| Item | Source | Read | On the M2 path |
|---|---|---|---|
| Gorenflo (T9-D3) | NUREG/IA-0522 eqs. (3.18)–(3.23), as printed (D36) | yes | yes |
| Thom | SI form from secondary sources | **no** | no (comparison law) |
| Jens–Lottes | ANL-4627 | yes | no (not admissible for M2, D36) |
| **Davis–Anderson δ of ψ_δ (T9-D4)** | AIChE J. 12 (1966) 774; no secondary read | **no** | **yes: gate blocker** |
| **Nu_ext = (16 + (0.36 Pr^{2/3} Re)²)^{1/4} (T9-D6)** | Ranz–Marshall form; original not located, no secondary read | **no** | **yes: gate blocker** |
| Nu_int = 2π²/3 | derived below | — | yes |
| δ_c = 25 µm | NUREG/IA-0522 §5 (TRACE annular-film breakdown; T9 uses it for the wall weights) | yes | yes |
| Bestion V_gj = 0.188 √(g D_h Δρ/ρ_2) | INL/EXT-17-41653 eq. (77), a secondary that prints it; Bestion (1990) not read | yes | yes |
| Ishii drift velocities | ANL-77-47 | yes | yes |
| Surface tension | IAPWS R1-76(2014): σ = B τ^μ (1 + bτ), B = 235.8 mN/m, b = −0.625, μ = 1.256, T_c = 647.096 K. Read in the release PDF (iapws.org, SHA-256 `77d07ae4c6d473806b73f982d4c031b927db02a5718bd3c25cd7a03c3321587d`); Table 1, column 4 is reproduced to its rounding | yes | yes |
| Friction factor of T9-D7 | `churchill_colebrook` (D33; WP-FRIC) | yes | yes |
| c_d = 2 | chosen constant of T9-D6, reported (D16) | — | yes |

The two unread items are behind named inputs (`onset_model::davis_anderson`, `interphase_nusselt::ranz_marshall_power_mean`). They block gate M2 until a source that prints them has been read: a primary, or a secondary cited as such. T9's review (#120) names a candidate secondary for δ, OSTI 1259849 eq. (17), with contact angle 90°.

**Nu_int = 2π²/3 (derivation).** Consider conduction inside a sphere of radius R whose surface is held at a fixed temperature. At long times the excess temperature is the first eigenmode, θ ∝ sin(πr/R)/r · e^{−π²κt/R²}, so the mean excess decays as dθ̄/dt = −(π²κ/R²) θ̄. The energy balance ρc_p (4/3)πR³ dθ̄/dt = −h 4πR² θ̄ then gives h = π²k/(3R). With the diameter as the length, Nu = h·2R/k = 2π²/3.

## Tests (`tests/closures/`, label `closures`)

| Test | What |
|---|---|
| `test_closures_reference` | **Formula level.** Identical inputs go into the C++ kernels and into `t9_common.py`; the values are printed by `tools/closures/t9_reference.py` from #120 at dc8b634. This covers the boiling laws (B, m, q) at 1, 6.895 and 15 MPa, the weights, δ, q″_1, q″_2, q″_e, τ^w_k (Churchill 1977, as in the reference), C_i (bundle and pipe), H_1, H_2, K^T, ν and ω. The agreement is ≤ 4.1 × 10⁻¹⁵ relative, against a bound of 2⁸ u.<br>**Re-derived T9 figures.** Each is matched to the rounding of the printed value: the T9-D3 table of boiling coefficients (19.8 … 49.2 kW/m²K); the minimum Gorenflo exponent, 2.61; Gorenflo's reference point, 5586.7 W/m²K; Jens–Lottes, 9.209 K; T_s = 557.96 K; the Def. 2.2 derivatives; the onset superheats (0.36, 0.58, 0.88 K) and the Gorenflo flux there; δ = 0.035 K in the bundle (T9: 0.03–0.04 K); the §4 table (void and φ²_lo for x = 0.02–0.3); the phase-velocity enhancement of §3.2; and IAPWS R1-76 Table 1. |
| `test_closures_sg` | The evaporator resistance budget of T9 §7.2 and D36 at the SG design state. Consistency with #118: `convective_htc` equals `heat::LiquidConvection::htc` bit for bit, derivatives included, and dh_c/d(ρu) = 0 at rest. |
| `test_closures_jacobian` | `evaluate` with dual numbers in all 25 inputs, against the complex step. Ten states: subcooled and saturated boiling, every law, both drift models, two pressures, a wall below T_s, countercurrent laminar liquid, trace phases at 10⁻⁶, Churchill 1977 with Φ = 1.7 and roughness. Worst difference 4.2 × 10⁻¹², against a bound of 10⁵ u relative to the row scale (the tests/bn convention). The saturation derivatives are checked against differences, and the T_w derivatives against the analytic form of Def. 3.3. |
| `test_closures_smoothness` | The C¹ checks above and the negative controls; vanishing phase; mixture balances (worst residual 0.09 of 16 u × scale, 400 random states); entropy production ≥ 0 (minimum 8.2 × 10⁻⁵ W/(m³K)); admissibility; options must be named; the D30 blockers listed. |

### Fouling residual at the SG design state (T9-D3, D36)

Values in 10⁻⁶ m²K/W, referred to the outer tube surface, with the inputs of `t9_sg_budget.py`:

| | C++ | T9 / D36 |
|---|---|---|
| primary film (Dittus–Boelter n = 0.3), tube wall (k = 17.3 W/mK), 1/F12 | 33.01, 65.40, 132.61 | 33.0, 65.4, 132.6 |
| boiling side: Gorenflo / Thom / Jens–Lottes | 23.54 / 23.39 / 32.60 | 23.5 / 23.4 / 32.6 |
| fouling residual: Gorenflo / Thom / Jens–Lottes | +10.66 / +10.81 / +1.60 | +10.7 / +10.8 / +1.6 |
| U without fouling [kW/m²K] | 8.200 / 8.210 / 7.633 | 8.20 / 8.21 / 7.63 |
| Gorenflo: Gnielinski tube side; also k − 5 % | +8.83; +5.39 | +8.9; +5.5 |
| Jens–Lottes: same cases | −0.23; −3.67 | −0.2; −3.6 |

**Two findings from this table.** Neither changes a conclusion of T9-D3 or D36: Gorenflo stays positive in every case, and Jens–Lottes negative in the D36 cases.

1. **T9's checks leave out the critical enhancement λ₂ of the conductivity.** `t9_common.transport` calls `iapws._ThCond(rho, T)` without the phase data, and that function then sets λ₂ = 0. The T9 figures are reproduced with λ = λ₀λ₁, the R15-11 background (test helper `if97_phase(..., enhancement = false)`). The closures themselves use the full R15-11 conductivity of `stdg::eos::transport`, which changes the figures as follows:
   - the saturated-liquid λ at 6.895 MPa is 0.57454 W/mK instead of 0.56926 (+0.93 %), and the vapour λ is 0.06299 instead of 0.06115 (+3.0 %);
   - the fouling residuals become +10.95 (Gorenflo), +11.10 (Thom) and +1.90 (Jens–Lottes);
   - the D36 cases become +8.98 and +5.54 (Gorenflo), and −0.07 and −3.51 (Jens–Lottes);
   - the onset superheats become 0.358, 0.580 and 0.876 K.

   `test_closures_sg` prints both sets.
2. **The D36 figures are sums of rounded terms:** +10.7 − 1.8 = +8.9, then −3.4 gives +5.5. The unrounded values are +8.8, +5.4, −0.2 and −3.7. The test allows the rounding of every term.

## Decisions requested (#92)

1. The secondary-side single-phase correlation for h_c,1 and h_c,2. Proposal: Dittus–Boelter with n = 0.4, as T9's budget assumes.
2. The D30 blockers: δ (Davis–Anderson) and Nu_ext (Ranz–Marshall). Either a source is read, or the gate report lists them.
3. Confirm the admissibility semantics above.
4. Whether T9's figures should be regenerated with λ₂, which would change T9 §7.2 and D36 by ≤ 0.3 × 10⁻⁶ m²K/W. That is for the #120 fix agent and the decision authority.

## Follow-ups (declared, not in this work package)

1. **Slab hookup (with WP-L3):**
   - the BN `SystemLaw` source hook calls `evaluate` at each padded time node;
   - phase points come from the per-phase surrogate EOS, together with `stdg::eos::transport`, with their dual parts;
   - the saturation pair of the runtime surrogate (T9 §9 item 2): a `GibbsPhase` for surrogate A;
   - D17 magnitudes for the closure rows.

   `claude/wp-l3` was not pushed when this work package was done.
2. **WP-HSI:** a `heat::SurfaceClosure` that wraps the wall part of `evaluate`, with `num_inputs` in the layout of the BN `FluidPort`.
3. **The acceptance case of #92:** a boiling heated channel at SG conditions that reaches a steady state, with the outlet quality equal to the energy-balance value. This needs the slab.
4. **T9 §9 item 5:** the entropy sign of the wall groups (Prop. 2.4 and 3.4) on random metastable states. That needs IF97 metastable states and s_{2s}; it stays in `t9_entropy.py` until the slab hookup has the surrogate pair.
