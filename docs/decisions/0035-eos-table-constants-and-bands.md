# 0035. EOS surrogate tables: the g-row clamp, the transition-band figures of T3 R9.6, and R3V to 700.3 K

Status: Accepted

Source: PLAN.md D35, issue #63, PR #72

Decision authority ruling under D20 on three items of issue #63 that the review of PR #72 (L2-A) raised.

## Context

1. `tools/eos_fit` evaluates the g row of T3 §7, |δg| ≤ ½ (s_v − s_l)(T) · 0.35 mK, with T clamped at 623.15 K. T3 says "each state's own T (above T_c: the 623.15 K value)".
2. For the vapour band 100 to 125 kg/m³ at T ≤ 650 K the regenerated tables measure a mismatch between IF97 region 3 and eq. 15 of 0.51 K, 2.0 % in c² and 8.5 % in c_v. T3 R9.6 reports 0.107 K and 2.6 % in c_v.
3. Since the review, the region-3 vapour patch R3V spans 596 to 700.3 K, so that the band is `in_table` up to 700 K. Between 650 and 700 K and below the B23 line this uses the region-3 equation outside its IF97 range, and the blend deviates from eq. 15 by up to 9.4 % in c².

### Evidence

**E1. The literal g row cannot be met near T_c.** Review of PR #72, N2: with the region-3 Maxwell Δs, which vanishes at T_c, the ratios |δg|/tol were 5.0, 12.3 and 1.3 at 647.07 to 647.09 K for tables that pass every other row. The 0.35 mK is one tenth of IF97's own largest inconsistency in T_sat, 3.5 mK, measured between the Maxwell line of regions 1 and 2 and region 4 on 273.16 to 623.15 K (T3 §7, D7.4 item 1). That reference does not exist above 623.15 K, where the saturation line belongs to region 3.

**E2. T3 R9.6 is right on 623.15 to 650 K, and the band is wider than that.** Computed for this decision with the Python package `iapws` 1.5.5 (`docs/decisions/evidence/0035_vapour_band_mismatch.py`): eq. 15 state at (ρ, T), region-3 state at the same (ρ, e), 100 ≤ ρ ≤ 125 kg/m³.

| T range | max \|ΔT\| [K] | max \|Δc²\|/c² | max \|Δc_v\|/c_v |
|---|---|---|---|
| 615 to 620 K | 0.52 | 0.80 % | 8.6 % |
| 620 to 623.15 K | 0.22 | 0.46 % | 4.6 % |
| 623.15 to 650 K | 0.116 | 0.29 % | 2.63 % |
| 650 to 700 K (all below B23) | 2.27 | 0.71 % | 6.2 % |

The row 623.15 to 650 K reproduces T3 R9.6 (0.107 K, 2.9 × 10⁻³, 2.6 × 10⁻²). Region 3 is an IF97 equation for T ≥ 623.15 K and p ≥ p_B23(T). The band of the tables starts at T_low(ρ), 601.8 K at 100 kg/m³ (T3 D2.5), so below 623.15 K it uses region 3 below its range, and the mismatch grows as the table of this evidence shows. The 0.51 K and 8.5 % of PR #72 are that part. Both discrepancies, below 623.15 K and above 650 K, have the same cause: region 3 outside its IF97 range.

**E3. The band states are stable.** PR #72 `build_report.txt`: every blend-zone sample has c_v > 0, (∂p/∂ρ)_T > 0 and c² > 0, and states at ± 1 ulp of every band edge over the full claimed range are `in_table` (800 of 800 per edge). The largest c² deviation, 9.4 %, is far below the θ ~ 1 at which T3 P7.2 would lose hyperbolicity.

**E4. Without the extension there is a status cliff.** Review of PR #72, B3: before the extension a relative step of 2 × 10⁻⁵ in ρ at 680 to 700 K took an `in_table` state to `invalid`. Under D19 `invalid` is inadmissible and stops the solve.

**E5. The pressurizer state lies in both transition bands.** IF97 at 2,250 psia (15.513 MPa), computed with `iapws` 1.5.5: T_sat = 618.01 K, ρ″ = 102.07 kg/m³, ρ′ = 594.1 kg/m³. The vapour is inside the band 100 to 125 kg/m³ (blend coordinate 0.092, septic weight 0.0020) at a temperature below 623.15 K; the liquid is inside the liquid band 605 to 623.15 K. At M2 the pressurizer temperature is a predicted quantity with a tolerance of 0.33 K (ADR 0021, ADR 0023). At M1 the pressurizer liquid enters only through the weight of a stagnant column of about 12 psi.

## Decision

### 1. The g row (issue #63, clamp)

- The g row of T3 §7 is |δg| ≤ ½ Δs₁₂(min(T, 623.15 K)) · 0.35 mK, with Δs₁₂ the entropy difference of IF97 regions 1 and 2 on the region-4 line. This is what `tools/eos_fit` implements, and it becomes the text of T3 §7. 623.15 K is the upper end of the range on which the 3.5 mK was measured (E1), not a chosen number.
- Between 623.15 K and T_c the row no longer bounds the shift of the saturation temperature. That shift is reported instead: `build_report.txt` gives δT_sat and δp_sat of the surrogate pair against the region-3 Maxwell line at 625, 630, 635, 640, 645 and 646 K. It is a reported figure, not a gate.
- The 0.35 mK is a declared offline fit target, recorded in `meta tolerances`. D16 concerns solver tolerances and gates in library code; an offline target is allowed if it is declared and recorded with the table.

### 2. The transition-band figures (issue #63, T3 R9.6)

- T3 R9.6 gets an erratum by the theory track. Its vapour row holds for 623.15 ≤ T ≤ 650 K. The row is split into three temperature ranges (below 623.15 K, 623.15 to 650 K, 650 to 700 K) with the figures of the shipped tables, and the liquid row takes the figures of PR #72 (blend up to 1.8× (A) and 1.6× (B) of the mismatch in c_v).
- Reading (i) of R9.6 ("within 6 % in every second-derivative quantity") and the θ ≤ 1.6 × 10⁻² of P7.2 are restricted to 623.15 to 650 K. For the whole band the statement is the measured one: up to 9.4 % in c², 8.5 % in c_v, 1.0 K, all states stable (E3).
- The accuracy rows of T3 §7 are not claimed inside a transition band. They never were (R9.6); the data README and `meta` say so in one sentence per band.

### 3. R3V to 700.3 K (issue #63, PR #72 B3)

- The extension is accepted for table format v1. A smooth, stable blend that deviates by up to 9.4 % in c² is preferred to a cliff to `invalid` inside the claimed domain (E3, E4).
- The states stay `in_table` (D19: the band is inside the declared table set). A separate indicator `in_transition_band` (per phase) is returned next to the status, never changes it, and is counted and reported per run like `extended`. WP-EOS1 (ADR 0034) implements it.
- `domain_vapour` and the data README state that in the band 100 to 125 kg/m³ region 3 is used outside its IF97 range for T < 623.15 K and for T > 650 K below B23, with the figures of §2.
- Before gate M2, L2-V (PR #122) measures the saturation pair of the surrogate tables at 15.513 MPa against IF97: T_sat, ρ′, ρ″, h′, h″ (E5). If T_sat deviates by more than half the tolerance of the pressurizer temperature (the sensitivity rule of ADR 0023 §11), the band layout is revised before M2 by a recorded decision and a new format version. Candidates for that revision, not decided here: a vapour band above ρ″(623.15 K) = 113.6 kg/m³, and eq. 15 as owner of the band above 650 K.
- M1 is not affected: it has no vapour, and the liquid band enters only through the density of the pressurizer column.

## Alternatives considered

- **The literal g row with the region-3 Δs.** Rejected: it cannot be met by any table near T_c (E1).
- **No g row above 623.15 K.** Rejected: the potential error would be unbounded there; the clamped row keeps the 623.15 K bound.
- **Lower the claimed temperature near 100 kg/m³ instead of extending R3V.** Rejected: the cliff stays, and it lies between two valid region-2 states (E4).
- **Mark band states `extended`.** Rejected: D19 ties `extended` to the continuation outside the declared table set; the review of PR #72 asked for `in_table` in the band. A separate indicator gives the same information without changing admissibility semantics.
- **Redesign the bands now.** Rejected for L2-A: it changes the layout that was just verified, and M1 does not need it. The measurement that decides it is defined above.

## Consequences

- PR #72: no change to the tables. The README and `meta` sentences of §2 and §3 and the report lines of §1 are added before or after merge at the lead's choice.
- T3 gets an erratum for §7 (g row), R9.6 and P7.2.
- L2-V adds the 15.513 MPa saturation pair.
- The other items of issue #63 are not decided here.
