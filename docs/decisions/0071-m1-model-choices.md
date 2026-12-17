# 0071. Gate M1: bypass area, calibration stations, resolution, pump volume and fit order, stations of the compared quantities, initial parameters

Status: Accepted

Source: issue #89 (design-brief items B4 to B9 and addendum B11 of PR #153), ADR 0023 §2 and §5, ADR 0031 §8, ADR 0065, ADR 0066, T8 R12

Summary: **The bypass area is 3 % of the core flow area, 0.17475 m², as assumption U6 says; the rest of the brief is accepted.** Calibration stations as ADR 0023 §2; N = 4 for the network with the calibrated parameters at two mesh sizes; the pump is a volume node with the DCD volume, so G3 is not a reported failure; pump fit order M = 128 with M = 256 reported; compared quantities at the stations the brief lists; calibration starts from K = 0 and the registry magnitude of H_SECONDARY. ADR 0071.

## Context

- `steady-state.md` §5, U6: "flow area 3 % of the core flow area", range × 0.5 and × 2. `primary.net` has 0.18 m², from an equal-velocity argument. ADR 0023 §5: only K/A² is identified, and that is what is reported.
- ADR 0023 §2 fixes the positions of C1 to C4 and of the steam generator coefficient.
- ADR 0031 §8: the fit order M is an input without a library default; the report gives the figures for M and 2M. PR #114 characterised the INAC set at M = 128 (fit error 6e-3 in head, 4e-3 in torque).
- PR #153: G3 = 0 and G8 = 439.63 against 453.38 m³ (−3.03 %), of which 13.04 m³ is the four pump volumes.

## Decision

1. **B4, bypass area.** 0.17475 m² (3 % of 5.825 m²). `primary.net` is corrected; the equal-velocity value is dropped. K_BYPASS is uniform over BYP with the BYP area as reference, and K/A² is reported.
2. **B5, stations of the vessel losses.** Accepted, as ADR 0023 §2: the calibration equation of each segment is on the irrecoverable loss, Δp_total − ρ g Δz, between the stations of the brief; C1 coefficient at RV_IN → DC, C2 at LP → CORE, C3 uniform over CORE, C4 at UP → HL with the same value at both hot legs.
3. **B6, resolution.** N = 4 for the network (ADR 0066), TUBES with `h_max` 0.6. The certified state and every calibrated parameter are reported at `h_max` and `h_max`/2 (T8 R12); the gate is judged at the finer one, and the change of each parameter between the two is in the report.
4. **B7, pump volume.** Superseded by ADR 0065: the pump is a volume node with the DCD volume, from the fix of PR #150 on. G3 is then a computed value. What remains of G8 after the pump volumes is reported with its parts (spray line, leg lengths) and judged by the checker as any class G quantity.
5. **B8, stations of the compared quantities.** Accepted: A4 and A5 at mid-length of the cold and hot legs; A7 at the CORE end; A6 = (A4 + A5)/2 as the DCD defines it; A8 = h(A7) − h(core inlet); mass flows are face fluxes (T8 R8); volumetric flows with the local density; A16 to A19 with the core flow area and the rod share of the power; F1 the integral of the wall heat term over the tubes. The report also gives A4 and A5 at both ends of their legs.
6. **B9, initial parameters.** K = 0 for the six coefficients and H_SECONDARY at its registry magnitude. An initial value is a path input (D24 §2): it is reported and decides nothing.
7. **B11, pump fit order.** M = 128 is the input of the M1 case. The input report of ADR 0031 §8 gives the figures for 128 and 256, and the gate report quotes the fit error and the rated-point residuals. If a class P quantity differs between 128 and 256 by more than a tenth of its tolerance (the null-transient measure of `steady-state.md` §4.4), the finer fit is used and the report says so.

## Alternatives considered

- **Keep 0.18 m².** Rejected: it contradicts the recorded assumption, and no class P quantity depends on the choice.
- **Mixed degrees with degree 6 on the tubes.** Rejected in ADR 0066.
- **Keep G3 as a reported failure until the homologous pump is in the format.** Not needed (ADR 0065).

## Consequences

- PR #153: the data changes of items 1 and 3, and the report rows of items 3, 5 and 7.
- No change to `targets.json`.
