# 0056. Subcell finite-volume rows with gravity: accepted as they are; what they balance and what the measured residual is

Status: Accepted

Source: issue #91 (decision request 1 of PR #148), review 6384807451 (verified item 3)

Summary: **The subcell rows are kept without hydrostatic reconstruction.** They balance their own rest states exactly: measured 1.1e-3 of the rounding bound with gravity and jumps of α and A when the density is uniform. The reported 4e7 is the residual of a continuous hydrostatic state read as subcell averages: of second order in the potential step where the density varies inside an element, of first order at a face where the density jumps. It is a truncation error of a first-order fallback, not a lost balance. The gate asserts the balanced case and reports the other two with their orders. A steady state is certified on the DG rows only, so D21 is not touched. The question returns with the first gate case with gravity that has subcell rows in an accepted slab. ADR 0056.

## Context

- PR #148, `test_l3_balance`: closed loop, K = 6, A and α with jumps, every phase with density a_e + b φ, φ a triangle wave of 1000 J/kg. DG rows: 0.0014 to 0.0045 of the rounding bound. Subcell rows without gravity: ≤ 0.0012. Subcell rows with gravity: 4.0e7 (4 FV elements) and 5.0e6 (6).
- The rows take the law's fluctuations between neighbouring subcell values with the subcell averages of the fields (`system_slab.hpp`, `fv_rows`); at a DG|FV face the DG side has the face value of φ and the FV side the average of its boundary subcell. The face kernel balances Δp_k⋆ = Δp_k + Δφ ∫Aα_kρ_k dσ / ∫Aα_k dσ = 0 on the primitive path (`docs/bn.md`).

Measured for this record, with a copy of `test_l3_balance` on `cecee5d` in which `b_rho`, `g_phi`, `a_e`, `area` and `alpha0` were varied (n = 3; ratio of max |R_i| to γ_n T_i):

| Rest state | N = 2, 4 FV | N = 2, 6 FV | N = 3, 6 FV |
|---|---|---|---|
| uniform density (b = 0, equal a_e), jumps of A and α, φ amplitude 1000 | 0.0011 | 0.0011 | 0.0010 |
| the same, amplitude 500 | 0.00096 | 0.00095 | 0.00077 |
| density linear in φ (b = −2e-3, equal a_e), amplitude 1000 / 500 | 9.65e5 / 2.41e5 | 9.65e5 / 2.41e5 | 1.39e5 / 3.47e4 |
| density jumps at faces (b = 0, the test's a_e), A and α uniform, 1000 / 500 | 3.75e7 / 1.87e7 | 0.0012 / 0.0011 | 0.0010 / 0.0007 |
| the test's state with b = 0 (jumps of density, A and α), 1000 / 500 | 4.05e7 / 2.02e7 | 5.05e6 / 2.52e6 | 2.2e6 / 1.1e6 |

The review found the same three classes (1.1e-3, 9.7e5, 4.05e7).

## Decision

1. **The rows stay.** Option "accept", with the statement corrected: the rows are well-balanced in the sense of the face kernel, for subcell values. A state whose subcell values satisfy Δp_k⋆ = 0 across every subcell face and every DG|FV face is preserved to rounding.
2. **What the 4e7 is** (derivation, confirmed by the table). The subcell averages of a state that is hydrostatic pointwise satisfy Δp_k⋆ = 0 only if the density is uniform. Otherwise:
   - *inside an element*, density a + bφ: the average pressures differ by −aΔφ̄ − (b/2)(Δ(φ̄²) + ΔVar φ) and the path gives −aΔφ̄ − (b/2)Δ(φ̄²); the defect (b/2) ΔVar φ is of second order in the potential step (ratio 4.00 on halving the amplitude) and is there because the CGL subcells have unequal sizes;
   - *at a face with a density jump*, the two states sit at potential distances d_L, d_R from the face and the path mean of the density differs from the jump profile; without jumps of A and α the defect is (ρ_R − ρ_L)(d_L − d_R)/2, which vanishes between two FV elements of equal size and not at a DG|FV face (d = 0 on the DG side); with jumps of A or α the weights of the path mean add a term of the same order. First order in the potential step (ratio 2.00).
3. **Gate.** `test_l3_balance` asserts the uniform-density case with gravity and jumps of α and A for every flag pattern against the rounding bound. It reports the two other classes on three amplitudes with the observed order, and the two-sided verdict for 2 and for 1. The three numbers of the review go into `docs/gates/L3.md`, and G2 reads "met for DG rows; subcell rows balance their own rest states; the reading of a DG rest state is a truncation error".
4. **No hydrostatic reconstruction now.** Reasons: (i) it needs an equilibrium to reconstruct, and for several phases at one pressure there is none (T2 Remark 6.3); a per-phase constant-density reconstruction is possible but changes the rows, their tangent and the conservation identity, and has no derivation in the theory track; (ii) flagged elements arise from an inadmissible state or a failed solve, not at rest; (iii) the rows are first order, and this error is of their order or smaller.
5. **Steady state.** A steady state is certified (D24 §6) on the DG rows, with no flagged element; a state that needs subcell rows is not a certified steady state. `tau_mean_linearization` already refuses flags. D21 and M1 are therefore not touched by this record.
6. **Return.** Every gate case with gravity reports its FV element-slabs. The first such case with a non-zero count in an accepted slab reports, for the flagged elements at the slab start, the largest |Δp_k⋆| over their subcell faces relative to the phase pressure, and its figure of merit with the flags forced off where that run is admissible. The decision authority then confirms this record or asks the theory track for the per-phase constant-density reconstruction.

## Alternatives considered

- **Hydrostatic reconstruction of the subcell states** or, equivalently, a three-segment path (potential change at the left state, jump at fixed potential, potential change at the right state). Removes the first-order terms. Not adopted now, Decision 4.
- **Evaluate the FV side of a DG|FV face at the face potential.** Removes the mixed-face term for uniform A and α only, and pairs a subcell average with a field value it does not belong to.

## Consequences

- **PR #148:** the test and the report as in Decision 3; `docs/dg-systems.md` §4 replaces "FV rows with gravity are not well-balanced" by the statement of Decision 1 and 2.
- L1-D note §9 item 8 (well-balancing of the FV rows) is answered by this record for the path-conservative rows.
