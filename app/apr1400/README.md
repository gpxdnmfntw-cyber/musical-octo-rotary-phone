# app/apr1400: APR1400 public plant data and primary-loop network

Geometry and component data needed to build the stdg model of the APR1400 full-power steady state
(WP-DATA, issue #79). Steady-state **target** values (power, temperatures, flows, pressures) are
not repeated here; they are in `docs/validation/apr1400-steady-state.md`.

| File | Content |
|---|---|
| `plant.kv` | Every value with unit, source (document, page, table or section) and note. Plain text `key = value \| unit \| source \| note`; the repository has no YAML, so a plain format was chosen |
| `primary.net` | First `stdg-net 1` sketch of the primary loop (docs/net-format.md), parsed by `tests/net/test_net.cpp` (`apr1400_primary_sketch`) |

## Rules used

- Only public NRC documents. Values are facts and numbers; no text is copied.
- `not_public` means the value was looked for in the sources named on that line and is not there. The
  usual reason is that the DCD gives it only as a figure or in a proprietary report not on the NRC site.
- `derived` means computed here; the derivation is in the note of that line. Unit conversions from the
  DCD's kg/cm2A, kcal, L/min and US units to SI are not marked as derived.
- DCD pressures are kg/cm2A, 1 kg/cm2 = 98066.5 Pa.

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
| Elbow counts and radii | found (D4 T4.4-6); elbow, nozzle and pipe loss coefficients: not public |
| Pipe wall roughness | not public |
| RV downcomer, lower plenum, core, upper plenum, upper head: length, elevations, flow area, volume | found (D4 T4.4-8) |
| RV inside diameter, height, nozzle IDs and counts | found (D1 T1.3-1, D5 S5.3.3.1) |
| RV volume not in T4.4-8 regions (about 65 m3 of 164.48) | not public as an itemised split |
| Core bypass paths and fractions | found (D4 T4.4-3: 3.0 % design maximum, 2.4 % best estimate, four paths); path areas and K: not public |
| RV pressure losses by region | found (D4 T4.4-4); K values: not public |
| Assemblies, rods per assembly, active length, pitch, rod OD, clad thickness, pellet OD, gap, materials | found (D4 T4.1-1, T4.2-1) |
| Guide thimble count, material, flow area, hydraulic diameter, grids | counts, material, flow area, hydraulic diameter found; thimble diameters and grid K: not public |
| Peaking factors (Fr 1.55, Fq nuclear 2.28, total 2.35, engineering 1.03, Fq limit 2.43, 1.26 axial peak) | found as design factors (D4 T4.4-1, T4.1-3) |
| Radial and axial relative power maps | not public as tables (figures only: D4 Fig. 4.4-1..4.4-3, 4.3-4..4.3-27) |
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
   (assumed). Elbows (35 deg hot leg, 90 deg and others in the cold side) are counted but not placed.
2. **Loss coefficients.** No K values for the RCS or vessel, only the best-estimate vessel pressure
   drops (D4 T4.4-4, 4.11e5 Pa total) and the process data of D5 T5.1.1-2. K values must be fitted
   to the DCD pressure profile or to the DCD flow; `primary.net` carries none.
3. **RCP characteristics.** Rated point only. Head versus flow and the homologous/four-quadrant curves
   are not published; the sketch uses a constant pressure rise derived from the rated head and the
   DCD density, 8.0136e5 Pa, which is 6 % above the pressure rise implied by the process data
   (7.55e5 Pa). Which of the two matches the steady state must be chosen in the steady-state work.
4. **Vessel internals.** Region volumes and areas are given (D4 T4.4-8) but they cover only about 99 m3 of
   the 164.48 m3 cold volume, and the bypass path areas and K values are not public. The sketch uses a
   single vessel volume; the 3.0 % (2.4 % best estimate) bypass has to be imposed as a flow split.
5. **Steam generator secondary side.** No secondary volume, level geometry, downcomer or riser sizes, or
   recirculation ratio. Only total inventory (98,895 kg per SG), heat transfer area, overall
   coefficients (evaporator 7541, economizer 3345 W/m2K) and steam and feed flows are given. A
   heat-transfer-coefficient or UA-based secondary model is required.
6. **U-tube shape.** One equivalent tube is used: DCD length 20.7 m and 11.54 m apex, shaped as a
   rectangular U (legs 9.49 m, top 1.72 m, derived). Tube length spread and tube support geometry
   are not public.
7. **Core power map and axial shape.** Only design peaking factors, not an expected distribution.
8. **Pressurizer.** Wall mass, spray valve and heater group split are not public.
9. **Dataset inconsistencies in the DCD** (all recorded in `plant.kv`): the core flow area is 5.825 m2
   in D4 T4.1-1 and 5.65 m2 in T4.4-8; the SG steam nozzle ID is 0.7112 m in T5.4.2-1 and 0.72662 m in
   S5.4.13.2 and D10; the SG liquid mass is 98,895 kg in T5.4.2-1 against 89,721 kg in a Chapter 15
   radiological case; RV cladding minimum thickness is printed as 0.318 m (taken as 0.318 cm).
