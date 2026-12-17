# 0069. Gate M1: the fuel rod and the steam generator tube wall enter the fluid in their steady limit

Status: Accepted

Source: issue #89 (design-brief items B1 and B2 of PR #153), ADR 0008, ADR 0023 §7 to §9, ADR 0032, ADR 0051, ADR 0053 §2

Summary: **At M1 the coolant receives the prescribed linear power of the core and, in the tubes, the heat flux of the exact steady series resistance of the wall; the wall unknowns are not part of the M1 solve.** For radial conduction without axial conduction this is the steady state of the coupled model, not an approximation of it, so no class P or class C quantity changes. The structures of WP-HS are solved afterwards on the certified coolant state for the reported fuel and wall temperatures, and the mismatch between their surface heat flux and the series value is reported. The gate wording says so. Coupled walls (WP-HSI) are required for RT1 and M2, and a snapshot for the simulator is solved with them. ADR 0069.

## Context

- ADR 0008: heat structures conduct radially only. ADR 0023 §9: the power shape is prescribed (U9), 97.5 % through the rods and 2.5 % directly in the coolant. ADR 0023 §7: at M1 the secondary side is a uniform sink at the saturation temperature of F4 with one calibrated secondary coefficient.
- With the power imposed and no axial conduction, the steady heat flow from a rod to the coolant at an axial station is the power generated at that station, whatever the gap and the conductivities are. For the tube wall, the steady radial heat flow per unit length is constant through the layers; with a conductivity that depends on temperature the Kirchhoff integral gives the wall term exactly.
- WP-HSI (#130) has not started (ADR 0068). ADR 0051 ruled how the M1 structures are declared and left B1 and B2 open.
- `steady-state.md` §4.4: the compared state is a root of the steady residual of the full coupled model, and the null transient lasts ten times the longest of the loop transit time and the fuel rod time constant of the model. Fuel temperatures are class R.
- ADR 0053 §2: an IC snapshot is a root of the residual that runs online.
- No computation was run for this record.

## Decision

1. **Core (B1).** The coolant of CORE receives the whole core power A1 as the prescribed linear heat rate of the pipe law (ADR 0068 §2), with the shape of U9 normalised to unit integral over the active length: 97.5 % is the surface heat of the rods and 2.5 % is deposited directly, both with the same shape (ADR 0023 §9), so their sum is what the coolant sees. The bypass receives nothing.
2. **Fuel rod.** The WP-HS rod (pellet, gap, cladding, ADR 0051) is solved as a stand-alone steady structure on the certified coolant state, with the Dittus–Boelter surface coefficient of U31. Its temperatures are the reported class R values, and its time constant is the `fuel_rod` reference time of the null transient.
3. **Tube wall (B2).** Over the heated 19.391 m of each tube pipe, with 0.6515 m unheated at each end (ADR 0023 §8), the wall heat term of the pipe law is the series of: the tube-side film (Dittus–Boelter, n = 0.3, U31, the `nusselt` function of PR #118); the wall, through the Kirchhoff integral of the alloy 690 series of `stdg::heat` (U30); and 1/H_SECONDARY on the outer surface against the saturation temperature at F4. H_SECONDARY is the class C parameter and its derivative is exact.
   - The alloy 690 series is linear in temperature, so the heat flow per unit length is the root of a quadratic: a closed form with a fixed operation count. The physical root is the one that is continuous with the constant-conductivity limit; the pull request states it.
   - The functions are those of `stdg::heat` and `stdg::eos::transport`. No correlation or material value is written a second time in `app/apr1400`.
4. **Check against the discrete structure.** The WP-HS tube-wall structure is solved stand-alone on the certified state with the same boundary data. The gate report gives, per axial station, the difference between its inner-surface heat flux and the series value, relative to the series value, and the largest one. It is reported, not judged: it measures the radial discretization of the structure, which the M1 solve does not contain.
5. **Null transient at M1.** It runs the same model, with the walls in their steady limit. Its duration uses the rod time constant of item 2. The report states that the M1 null transient does not test the thermal inertia of the walls.
6. **Wording.** The M1 statement of `steady-state.md` §4.5 is extended in the gate report: "primary side, with the secondary side imposed and the walls in their steady limit".
7. **Not the simulator's model.** The wall heat term enters through the one slot of ADR 0068 §2. WP-HSI replaces what fills the slot by the coupled structures; RT1 and M2 use the coupled model, and their snapshots are solved with it offline (ADR 0053 §2). Nothing in the driver may assume that a wall has no unknowns.
8. The item of ADR 0030 §3 stands: Dittus–Boelter and the transition bounds are `not read` until WP-HS has read a source that prints them, and M1 does not close before that.

## Alternatives considered

- **Coupled structures at M1.** Rejected for the gate (ADR 0068, alternatives).
- **A constant wall conductivity** (17.3 or 17.5 W/(m K)). Rejected: ADR 0032 §4 makes the series the model value.
- **Leave the rod out of M1 entirely.** Rejected: the fuel temperatures are reported quantities of the gate and the rod time constant is a reference time.

## Consequences

- PR #153: items 1 to 6. The wall term and its tests (Jacobian against a complex step, the parameter column, the limit of constant conductivity) are in `app/apr1400` or, if WP-HS prefers, a header of `stdg::heat` contributed through PR #118; the lead decides the place when both sessions have answered.
- The calibrated H_SECONDARY of M1 belongs to the series model. With coupled walls it is calibrated again offline; the two values are reported side by side when the second exists.
- `steady-state.md` §4.5 gets the wording of item 6 with the gate pull request.
