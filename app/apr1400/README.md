# app/apr1400: APR1400 public plant data and primary-loop network

Geometry and component data needed to build the stdg model of the APR1400 full-power steady state
(WP-DATA, issue #79). Steady-state **target** values (power, temperatures, flows, pressures) are
not repeated here; they are in `app/apr1400/validation/steady-state.md`.

| File | Content |
|---|---|
| `plant.kv` | Every value with unit, source (document, page, table or section) and note. Plain text `key = value \| unit \| source \| note`; the repository has no YAML, so a plain format was chosen |
| `primary.net` | `stdg-net 1` sketch 2 of the primary loop (docs/net-format.md) with the choices of ADR 0023 / PLAN.md D23; parsed and checked (vessel 164.48 m3, steam generator 86.81 m3, surge line 1.17 m3) by `tests/net/test_net.cpp` (`apr1400_primary_sketch`) |
| `m1/` | Gate M1 driver (WP-S1, issue #89): builds the M1 network from `primary.net` and `plant.kv`, computes G1-G8, maps the class C parameters, checks the model components and writes the results file of the WP-ACC checker. Built and tested from `tests/apr1400/`; report in `docs/gates/M1.md` |
| `validation/steady-state.md` | Steady-state targets and acceptance metric (PR #97) |

## Rules used

- Only public NRC documents. Values are facts and numbers; no text is copied.
- `not_public` means the value was looked for in the sources named on that line and is not there. The
  usual reason is that the DCD gives it only as a figure or in a proprietary report not on the NRC site.
- `derived` means computed here; the derivation is in the note of that line. Unit conversions from the
  DCD's kg/cm2A, kcal, L/min and US units to SI are not marked as derived.
- DCD pressures are kg/cm2A, 1 kg/cm2 = 98066.5 Pa.

**Terms:** The data are transcribed from U.S. NRC public documents (APR1400 Design Control Document, NRC ADAMS). U.S. government documents published by the NRC are publicly available. The DCD was authored by KHNP/KEPCO, not the U.S. government, so no public-domain status is claimed for its text. Only facts (numbers) were transcribed; no text is copied.

## Sources

All are in ADAMS (https://adamswebsearch2.nrc.gov/webSearch2/main.jsp?AccessionNumber=...).

| Id | Document | ADAMS |
|---|---|---|
| D1 | APR1400 DCD Tier 2, Rev. 3 (Aug 2018), Chapter 1 | ML18228A648 |
| D4 | Same, Chapter 4 Reactor | ML18228A651 |
| D5 | Same, Chapter 5 Reactor Coolant System and Connecting Systems | ML18228A652 |
| D10 | Same, Chapter 10 Steam and Power Conversion System | ML18228A657 |
| D15 | Same, Chapter 15 Transient and Accident Analyses | ML18228A662 |
| D5r0 | DCD Tier 2, Rev. 0 (Dec 2014), Chapter 5 | ML15006A044 |
| FSER5 | Final Safety Evaluation Report, Chapter 5 | ML18211A569 |

Pages are the DCD page labels (for example 5.4-91), not PDF page numbers. The DCD page-and-table
numbers were read from the ADAMS text of each document (the nrc.gov PDF links return 403 to scripted
clients).

Revisions looked at: Rev. 3 for all values; Rev. 0 of Chapter 5 only, to see what changed
(RV volume 166.3 to 164.48 m3, surge line 1.3 to 1.17 m3, spray line 0.5 to 0.45 m3, system volume
455.3 to 453.4 m3; RCP, SG and pressurizer tables unchanged). Revisions 1 and 2 and the other
chapters of Rev. 0 were not examined. The RAIs were not read beyond what the FSER Chapter 5 cites
(RAI 307-7835 concerns the seal cooler, not pump curves); the FSER chapters 4 and 15 were not read.

## Coverage

| Item | Status |
|---|---|
| Loop count, 2 hot legs, 4 suction + 4 discharge legs, 4 RCPs, pressurizer on Loop 2 hot leg | found (D5 S5.1, S5.4.3.2) |
| Pipe inside diameters (42 in hot leg, 30 in suction and discharge legs, 12 in surge line, 4 to 3 in spray line) | found |
| Pipe lengths, elevations, flow areas, volumes for hot, suction, discharge legs and surge line | found (D4 T4.4-8), elevations relative to the RV nozzle centreline |
| Loop volumes (RV, SG, RCP, pressurizer, piping, total 453.4 m3) | found (D5 T5.1.1-3, T5.1.1-1), sum checked |
| Plan-view layout, horizontal run of each pipe, surge nozzle position on the hot leg | not public (drawings only, D5 Fig. 5.1.3-1, -2) |
| Surge-line tee (junction `JSURGE`) volume | not public; `primary.net` uses the tee volume A D = 0.95354 m3 of T6 (hot-leg area x ID), taken from the two hot-leg pipes so the hot leg keeps 3.84 m3 (WP-JCT, PR #150; ruling on #87, D65) |
| Elbow counts and radii | found (D4 T4.4-6); all four 30 in elbows of a pump are assigned to its suction leg (ADR 0023); elbow, nozzle and pipe loss coefficients: not public |
| Pipe wall roughness | not public; 0.05 mm is ASSUMED in `primary.net` and `plant.kv` (ADR 0023 U2) |
| RV downcomer, lower plenum, core, upper plenum, upper head: length, elevations, flow area, volume | found (D4 T4.4-8) |
| RV inside diameter, height, nozzle IDs and counts | found (D1 T1.3-1, D5 S5.3.3.1) |
| RV volume not in T4.4-8 regions (65.28 m3 of 164.48) | not public as an itemised split; spread over the three elevation gaps by ADR 0023 (`vessel.internal_volume_not_itemised`) |
| RV outlet nozzle (+0.57 / -0.57 m, 1.22 m, 0.89 m2) and DVI nozzle (2.21 / 1.99 m, 0.53 m, 0.04 m2) elevations | found (D4 T4.4-8) |
| RCP heat input to RCS, 24.6 MWt | found (D4 T4.4-9, p. 4.4-41) |
| RCP suction nozzle elevation | not public (`suction_leg.low_run_centreline_elevation` -2.66 m is the low run centreline of the leg, derived) |
| Core bypass paths and fractions | found (D4 T4.4-3: 3.0 % design maximum, 2.4 % best estimate, four paths); path areas and K: not public |
| RV pressure losses by region | found (D4 T4.4-4); K values: not public |
| Assemblies, rods per assembly, active length, pitch, rod OD, clad thickness, pellet OD, gap, materials | found (D4 T4.1-1, T4.2-1) |
| Guide thimble count, material, flow area, hydraulic diameter, grids | counts, material, flow area, hydraulic diameter found; thimble diameters and grid K: not public |
| Peaking factors (Fr 1.55, Fq nuclear 2.28, total 2.35, engineering 1.03, Fq limit 2.43, 1.26 axial peak) | found as design factors (D4 T4.4-1, T4.1-3) |
| Radial and axial relative power maps | not public as tables (figures only: D4 Fig. 4.4-1..4.4-3, 4.3-4..4.3-27). The text layer of Fig. 4.4-1 (p. 4.4-43) has 69 pairs of assembly-average / maximum rod radial factors (0.61 to 1.22 and 0.95 to 1.31) without their grid positions; the text of Fig. 4.4-2 has no numbers. ADR 0023 does not use them (average channel) |
| SG tube count, OD, wall, material, area, length, pitch | found (D5 T5.4.2-1, S5.4.2) |
| SG plugging margin | found, 10 % of surface (D5 p.5.4-14); count of plugged tubes at start: not applicable (no plugging in a new design) |
| SG primary volume, plenums, nozzles | found |
| SG secondary volume, downcomer and riser geometry, recirculation ratio, water-level geometry | not public (D5 S5.4.2, T5.4.2-1; only the inventory 98,895 kg per SG is given) |
| SG secondary design pressure, steam pressure and flow, feed temperature | found (D5 T5.4.2-1, D10 T10.1-1); the targets are the other work package's |
| Economizer and downcomer feed split | found as flows (D10 T10.1-1), ratio 90 / 10 derived |
| RCP head, flow, speed, power, inertia, volume, NPSH | found (D5 T5.4.1-1) |
| RCP homologous, head-flow, torque, efficiency and coastdown curves | not public (D5 S5.4.1, D15 S15.0.2.2.2 and FSER5 only name them) |
| Pressurizer volume, level, cross-section, heater capacity and count, spray flow | found (D5 T5.4.10-1, Fig. 5.4.10-1; D4 T4.4-8) |
| Pressurizer wall metal, spray valve data, heater group split | not public |
| Main steam line count and ID, feed and steam conditions | found (D10 T10.3.2-1, T10.1-1) |
| Main steam and feed line lengths and elevations, feed ring and downcomer inside the SG | not public (drawings only) |

## Gaps that force modelling assumptions

1. **Plan layout and nozzle positions.** Only lengths and elevations are tabulated, so each pipe is laid
   out straight in the x-z plane. The surge nozzle position on the Loop 2 hot leg is taken at mid-length
   (assumed). Elbows (35 deg hot leg, the 30 in elbows of the suction legs) are counted but not placed.
2. **Loss coefficients.** No K values for the RCS or vessel, only the best-estimate vessel pressure
   drops (D4 T4.4-4, 4.11e5 Pa total) and the process data of D5 T5.1.1-2. K values must be fitted
   to the DCD pressure profile or to the DCD flow; `primary.net` carries none.
3. **RCP characteristics.** Rated point only. Head versus flow and the homologous/four-quadrant curves
   are not published; ADR 0023 uses a homologous model through the rated point (WP-PUMP, PR #114) and reports the
   pressure rise. The net format cannot express it yet: `primary.net` keeps a constant pressure rise,
   8.0136e5 Pa (rated head, DCD density), as a clearly marked placeholder. It is 6 % above the pressure
   rise implied by the process data (7.55e5 Pa).
4. **Vessel internals.** Region volumes and areas are given (D4 T4.4-8) but they cover only 99.2 m3 of
   the 164.48 m3 cold volume, and the bypass path areas and K values are not public. The sketch has
   downcomer, lower plenum, core, outlet plenum and an upper-head stub, the 65.28 m3 not itemised spread
   over the three elevation gaps, and one unheated bypass channel (area 0.17475 m2 assumed, 3 % of the core flow area: U6, ADR 0071) for the 3.0 %.
5. **Steam generator secondary side.** No secondary volume, level geometry, downcomer or riser sizes, or
   recirculation ratio. Only total inventory (98,895 kg per SG), heat transfer area, overall
   coefficients (evaporator 7541, economizer 3345 W/m2K) and steam and feed flows are given. A
   heat-transfer-coefficient or UA-based secondary model is required.
6. **U-tube shape.** One equivalent tube is used: DCD length 20.7 m and 11.54 m apex, shaped as two straight
   legs of 7.98 m and a semicircle of radius 1.507 m (ADR 0023; 20.694 m, derived). Tube length spread and tube support geometry
   are not public.
7. **Core power map and axial shape.** Only design peaking factors, not an expected distribution.
8. **Pressurizer.** Wall mass, spray valve and heater group split are not public.
9. **Dataset inconsistencies in the DCD** (all recorded in `plant.kv`): the core flow area is 5.825 m2
   in D4 T4.1-1 and T4.4-1 (APR1400) and 5.65 m2 in T4.4-8, which is the System 80+ value of T4.4-1 (5.825 is used); the SG steam nozzle ID is 0.7112 m in T5.4.2-1 and 0.72662 m in
   S5.4.13.2 and D10; the SG liquid mass is 98,895 kg in T5.4.2-1 against 89,721 kg in a Chapter 15
   radiological case; RV cladding minimum thickness is printed as 0.318 m (taken as 0.318 cm).
