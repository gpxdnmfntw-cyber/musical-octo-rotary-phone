# 0075. T9 and D36 figures: regenerated with the full R15-11 conductivity and rounded once

Status: Accepted

Source: issue #92 (WP-CLOS decision request 6), PR #120 (finding of WP-CLOS of 2026-12-17), PR #161 (`test_closures_sg`), ADR 0032 §7, ADR 0036

Summary: **Every figure of T9 that uses a thermal conductivity is regenerated with the critical enhancement λ₂ of IAPWS R15-11, and sums are formed before rounding.** The model computes with the full conductivity (D32 §7: "λ₂ is kept"), so the chapter's figures must be those of the model. As reported by WP-CLOS the fouling residuals of the D36 cases become +10.95, +8.98 and +5.54 × 10⁻⁶ m² K/W with Gorenflo and +1.90, −0.07 and −3.51 with Jens–Lottes, against +10.7, +8.9, +5.5 and +1.6, −0.2, −3.6 as printed. No conclusion of T9-D3 or of ADR 0036 changes. ADR 0036 is read with these figures. ADR 0075.

## Context

- `t9_common.transport` (PR #120) calls `iapws._ThCond(rho, T)` without the phase data, and the package then sets λ₂ to zero. `stdg::eos::transport` and the closures use the full R15-11 conductivity (ADR 0032 §7).
- WP-CLOS (`test_closures_sg`, PR #161), fouling residual in 10⁻⁶ m² K/W at the steam generator design state:

  | | as printed in T9 and ADR 0036 | λ₀λ₁, unrounded | with λ₂ |
  |---|---|---|---|
  | Gorenflo / Thom / Jens–Lottes | +10.7 / +10.8 / +1.6 | +10.66 / +10.81 / +1.60 | +10.95 / +11.10 / +1.90 |
  | Gorenflo: Gnielinski film; also k − 5 % | +8.9; +5.5 | +8.83; +5.39 | +8.98; +5.54 |
  | Jens–Lottes: same cases | −0.2; −3.6 | −0.23; −3.67 | −0.07; −3.51 |

  With λ₂ the saturated-liquid conductivity at 6.895 MPa is 0.93 % higher and the vapour conductivity 3.0 %; the onset superheats become 0.358, 0.580 and 0.876 K. The printed +8.9 and +5.5 are sums of rounded terms.
- These figures are WP-CLOS's. The decision authority did not recompute them.
- ADR 0036 used the printed figures to rule that Gorenflo is the law of the M2 gate and that Jens–Lottes is not admissible for it.

## Decision

1. PR #120 passes the phase data to the conductivity in `t9_common.transport`, reruns `t9_all.py`, and replaces every figure that depends on a conductivity: §7.2, the T9-D3 budget, the D36 sensitivity rows, the onset superheats, and whatever else the rerun changes.
2. A printed figure is rounded once, from the unrounded result. A sum is formed from unrounded terms.
3. The friction table of §4 is regenerated with `churchill_colebrook` in the same rerun (ADR 0074 §4).
4. `test_closures_sg` of PR #161 asserts the regenerated figures with the full conductivity, to half a unit of the last printed digit. It may keep printing the λ₀λ₁ set; it no longer asserts it.
5. **ADR 0036 is read with the regenerated figures.** Its ruling stands: Gorenflo stays positive in the three cases; Jens–Lottes is negative in two of them and is not admissible as the law of the M2 gate. If the rerun of item 1 gives figures that differ from the table above in a way that changes a sign, the question returns to the decision authority before PR #120 is merged.
6. ADR 0036 is not edited. The erratum is listed on issue #141.

## Alternatives considered

- **Keep the figures and state that they are without λ₂.** Rejected: the chapter is the specification of the closures and of the M2 budget, and the code would then assert numbers that the model does not produce.
- **Drop λ₂ from the model.** Rejected by ADR 0032 §7.

## Consequences

- PR #120: items 1 to 3, before it is merged (ADR 0076).
- PR #161: item 4 in its fix round.
