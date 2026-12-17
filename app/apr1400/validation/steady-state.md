# APR1400 full-power steady state: target values and acceptance metric

This file defines the steady state that the APR1400 application (`app/apr1400/`) must reproduce, and how "matches the DCD to better than 1 %" is measured. It is the reference for decisions D21 and D23 (PLAN.md §1, ADRs 0021 and 0023) and for the gates M1 and M2 of the roadmap in [docs/roadmap-dcd-steady.md](../../../docs/roadmap-dcd-steady.md).

## 1. Sources

All values come from the APR1400 Design Control Document, Tier 2, APR1400-K-X-FS-14002-NP, Revision 3, August 2018 (KEPCO and KHNP), as published by the U.S. NRC.

| Key | Chapter | ADAMS accession |
|---|---|---|
| Ch4 | Chapter 4, Reactor | ML18228A651 |
| Ch5 | Chapter 5, Reactor Coolant System and Connecting Systems | ML18228A652 |
| Ch10 | Chapter 10, Steam and Power Conversion System | ML18228A657 |
| Ch15 | Chapter 15, Transient and Accident Analyses | ML18228A662 |

How the values were read: the text of each PDF was extracted on 2026-12-16 from `https://www.nrc.gov/docs/ML1822/<accession>.pdf` and the tables cited below were read in that text. The tables were read in full. The chapters were not read in full; they were searched by keyword. Values taken from a figure are marked "figure", because only the axis labels survive text extraction. Page numbers are the DCD's own page labels.

The DCD gives most values in two unit systems. The US customary values are round numbers (555 °F, 615 °F, 2,250 psia) and the metric values are conversions of them, so the US customary value is taken as the reference and converted exactly to SI here. The "DCD value" column quotes the DCD.

## 2. Reference state

The DCD tabulates one full-power state: 100 % power at the design minimum reactor coolant flow (Ch5 Table 5.1.1-2, note 1: "For steady state, 100 % power conditions"). That state is the target.

A best-estimate flow is defined in Ch4 §4.4.4.5.1 as the flow at which the pump head equals the loop head loss, but no numerical best-estimate flow was found in the Chapter 4 and Chapter 5 text searched. The safety analyses cover 95 % to 116 % of the design minimum flow (Ch15 Table 15.0-3). The best-estimate flow is therefore not a target. The model reports the flow it obtains with uncalibrated resistances as information only.

### 2.1 Core and reactor coolant system

| ID | Quantity | DCD value | SI | Source |
|---|---|---|---|---|
| A1 | Core thermal power | 3,983 MWt | 3983 MW | Ch4 Table 4.4-1, p. 4.4-30; Ch15 Table 15.6.5-1, p. 15.6-64 |
| A2 | Design thermal power including net heat addition from pumps | 4,000 MWt | 4000 MW | Ch5 Table 5.1.1-1, p. 5.1-6; Ch10 Table 10.1-1, p. 10.1-7 |
| A3 | Primary system (pressurizer) pressure | 2,250 psia (158.2 kg/cm²A) | 15.513 MPa | Ch4 Table 4.4-1; Ch5 Table 5.1.1-1 |
| A4 | Cold leg (reactor inlet) temperature | 555 °F (290.6 °C) | 563.71 K | Ch4 Table 4.4-1; Ch5 Table 5.1.1-1 |
| A5 | Hot leg (reactor outlet) temperature | 615 °F (323.9 °C) | 597.04 K | Ch4 Table 4.4-1; Ch5 Table 5.1.1-1 |
| A6 | Average temperature | 585 °F (307.2 °C) | 580.37 K | Ch5 Table 5.1.1-1 |
| A7 | Core-exit average coolant temperature | 617 °F (325.0 °C) | 598.15 K | Ch4 Table 4.4-1 |
| A8 | Average core enthalpy rise | 84.1 Btu/lbm (46.7 kcal/kg) | 195.6 kJ/kg | Ch4 Table 4.4-1 |
| A9 | RCS coolant mass flow (design minimum) | 166.6 × 10⁶ lbm/hr (75.6 × 10⁶ kg/hr) | 20 991 kg/s | Ch5 Table 5.1.1-1; Ch5 Table 5.1.1-2, p. 5.1-7; Ch15 Table 15.6.5-6, p. 15.6-70 |
| A10 | Design minimum primary coolant volumetric flow | 446,300 gpm (1,689,000 L/min) | 28.157 m³/s | Ch4 Table 4.4-1 |
| A11 | Core bypass flow, design maximum (best estimate) | 3.0 % (2.4 %) of vessel flow | — | Ch4 Table 4.4-1; Ch4 Table 4.4-3, p. 4.4-33 |
| A12 | Core mass flow | 161.6 × 10⁶ lbm/hr (73.3 × 10⁶ kg/hr) | 20 361 kg/s | Ch15 Table 15.6.5-6; Ch15 Table 15.6.5-1 |
| A13 | Design minimum core volumetric flow | 432,900 gpm (1,639,000 L/min) | 27.312 m³/s | Ch4 Table 4.4-1 |
| A14 | Mass flow per hot leg and per steam generator | 83.3 × 10⁶ lbm/hr | 10 496 kg/s | Ch5 Table 5.1.1-2; Ch5 Table 5.4.2-1, p. 5.4-91 |
| A15 | Mass flow per cold leg and per pump | 41.65 × 10⁶ lbm/hr | 5 247.8 kg/s | Ch5 Table 5.1.1-2 |
| A16 | Core average mass velocity | 2.58 × 10⁶ lbm/hr-ft² | 3 499 kg/(m² s) | Ch4 Table 4.4-1 |
| A17 | Core average coolant velocity | 16.2 ft/s (4.94 m/s) | 4.94 m/s | Ch4 Table 4.4-1 |
| A18 | Core average fuel rod heat flux | 190,735 Btu/hr-ft² | 601.7 kW/m² | Ch4 Table 4.4-1 |
| A19 | Average fuel rod linear heat rate | 5.46 kW/ft (179.2 W/cm) | 17.91 kW/m | Ch4 Table 4.4-1 |
| A20 | Fuel rod energy deposition fraction (average rod) | 0.975 | — | Ch4 Table 4.4-1 |

Geometry given with these values (model inputs, Ch4 Table 4.4-1): core flow area 62.7 ft² (5.83 m²), matrix subchannel hydraulic diameter 0.498 in (1.264 cm), total heat transfer area 69,470 ft² (6,454 m²), 56,876 active fuel rods.

### 2.2 Process data points (Ch5 Table 5.1.1-2, p. 5.1-7)

| ID | Point | Pressure, psia | Pressure, MPa | Temperature, °F | Mass flow, 10⁶ lbm/hr | Volumetric flow, gpm |
|---|---|---|---|---|---|---|
| B1 | Pressurizer | 2,250 | 15.513 | 652.7 | n/a | n/a |
| B2 | Steam generator 1 midpoint | 2,240 | 15.444 | 585.0 | 83.3 | 233,979 |
| B3 | Pump suction | 2,220 | 15.306 | 555.0 | 41.65 | 111,442 |
| B4 | Pump outlet | 2,330 | 16.065 | 555.0 | 41.65 | 111,442 |
| B5 | Reactor vessel midpoint | 2,300 | 15.858 | 587.8 | 166.6 | 469,840 |
| B6 | Hot leg | 2,260 | 15.582 | 615.0 | 83.3 | see note |
| B7 | Steam generator 2 midpoint | 2,240 | 15.444 | 585.0 | 83.3 | 233,979 |

Notes.

- The pressures in this table are multiples of 10 psia. They are treated as rounded to 10 psia.
- B6 volumetric flow: the DCD prints "940,076 L/min (284,342 gpm)". The two numbers disagree; 940,076 L/min is 248,342 gpm. The L/min value is used (15.668 m³/s) and the gpm value is treated as a misprint.
- The pump pressure rise implied by B4 − B3 is 110 psi (758 kPa), uncertain by up to 10 psi because both values are rounded.

### 2.3 Reactor vessel pressure losses (Ch4 Table 4.4-4, p. 4.4-34)

Ch4 §4.4.2.6.2 states that these losses are "at 100 percent power, the design minimum primary coolant flow, and an operating pressure of 158.2 kg/cm²A (2,250 psia)". The table title calls them best-estimate pressure losses.

| ID | Segment | Loss, psid | Loss, kPa | Temperature used, °F |
|---|---|---|---|---|
| C1 | Inlet nozzle and 90° turn | 7.7 | 53.1 | 555 |
| C2 | Downcomer, lower plenum and support structure | 15.0 | 103.4 | 555 |
| C3 | Fuel assembly | 19.9 | 137.2 | 585 |
| C4 | Fuel assembly outlet to outlet nozzle | 17.1 | 117.9 | 615 |
| C5 | Total | 59.7 | 411.6 | — |

The DCD gives no pressure loss for the steam generator primary side or the loop piping.

### 2.4 Reactor coolant pumps (Ch5 Table 5.4.1-1, p. 5.4-90)

| ID | Quantity | DCD value | SI |
|---|---|---|---|
| D1 | Rated total dynamic head (four-pump, full-power conditions) | 360 ft (109.7 m) | 109.73 m |
| D2 | Rated flow | 121,600 gpm (460,256 L/min) | 7.672 m³/s |
| D3 | Pump speed (four-pump, full-power conditions) | 1,190 rpm | 124.6 rad/s |
| D4 | Motor horsepower, hot; rated brake horsepower | 10,000 hp (7,457 kW) | 7.457 MW |
| D5 | Rotating inertia, pump and motor, minimum | 159,400 lb-ft² (6,717 kg-m²) | 6 717 kg m² |
| D6 | Suction temperature | 555 °F | 563.71 K |
| D7 | Pump heat input to the RCS, four pumps (Ch4 Table 4.4-9, p. 4.4-41) | 24.6 MWt | 24.6 MW |

The rated flow D2 is 9.1 % above the flow per pump at the reference state (B3, 111,442 gpm). Note 2 of the table says so: the rated flow exceeds the design minimum flow to give assurance that the minimum flow is reached. The head at the reference flow is not tabulated. No homologous curve data were found in the Chapter 5 text searched; Ch15 §15.0 mentions four-quadrant curves without giving data in the text searched.

Two further facts decide how the pump is treated (D23, ADR 0023).

- The rated head is 116.3 psi (802 kPa) at the cold leg density. The reference state has 91.7 % of the rated flow and a pump pressure rise of 110 psi, between 100 and 120 psi with the rounding. A head curve through the rated point gives 110 psi at that flow only if the head rises with flow, and stays below 120 psi only if its slope is flatter than −0.38 in rated units. The pressures of §2.2 are therefore not derived from the pump characteristic at 1,190 rpm.
- Ch4 Table 4.4-9 (p. 4.4-41) gives the pump heat input D7. It equals four times the rated hydraulic power ρgHQ with the DCD inlet density of 744.9 kg/m³. No shaft power at the operating point and no efficiency are given.

### 2.5 Pressurizer (Ch5 Table 5.4.10-1, p. 5.4-109; Ch5 Table 5.1.1-1)

| ID | Quantity | DCD value | SI |
|---|---|---|---|
| E1 | Normal operating pressure | 2,250 psia | 15.513 MPa |
| E2 | Normal operating temperature | 652.7 °F (344.8 °C) | 617.98 K |
| E3 | Internal free volume | 2,400 ft³ (68.0 m³) | 67.96 m³ |
| E4 | Water volume at full power | 1,171 ft³ (33.2 m³) | 33.16 m³ |
| E5 | Steam volume at full power | 1,260 ft³ (35.7 m³) | 35.68 m³ |
| E6 | Level setpoint at T_avg = 585 °F | 50 % (figure) | — |
| E7 | Initial level range in the safety analyses | 21 % to 60 % of the tap span | — |

Notes. E4 + E5 = 2,431 ft³, which is 1.3 % more than E3; the DCD does not explain the difference. E6 is read from the axis labels of Ch5 Figure 5.4.10-2 (p. 5.4-136): level setpoints 30 % and 50 %, temperatures 560.6 °F and 585.0 °F; the pairing of 50 % with 585 °F is an interpretation of the extracted labels and was not checked against the drawn curve. E7 is from Ch15 Table 15.0-3, p. 15.0-40.

### 2.6 Steam generators (Ch5 Table 5.4.2-1, pp. 5.4-91 to 5.4-92; Ch10 Table 10.1-1, p. 10.1-7)

| ID | Quantity | DCD value | SI | Source |
|---|---|---|---|---|
| F1 | Heat transfer rate per SG | 6.830 × 10⁹ Btu/hr (1.721 × 10⁹ kcal/hr) | 2001.7 MW | Ch5 Table 5.4.2-1 |
| F2 | Primary inlet / outlet temperature | 615 °F / 555 °F | 597.04 K / 563.71 K | Ch5 Table 5.4.2-1 |
| F3 | Primary coolant flow per SG | 83.3 × 10⁶ lb/hr | 10 496 kg/s | Ch5 Table 5.4.2-1 |
| F4 | Steam pressure, measured at the steam dome | 1,000 psia (70.3 kg/cm²A) | 6.895 MPa | Ch5 Table 5.4.2-1, note 2 |
| F5 | Steam flow per SG at 0.25 % moisture | 8.975 × 10⁶ lb/hr (4.070 × 10⁶ kg/hr) | 1130.8 kg/s | Ch5 Table 5.4.2-1 |
| F6 | Feedwater temperature at full power | 450 °F (232.22 °C) | 505.37 K | Ch5 Table 5.4.2-1; Ch10 Table 10.1-1 |
| F7 | Inventory per SG at normal water level and full power | 218,027 lbm (98,895 kg) | 98 895 kg | Ch5 Table 5.4.2-1 |
| F8 | Total main steam flow (MGR condition) | 17.95 × 10⁶ lb/hr | 2261.7 kg/s | Ch10 Table 10.1-1 |
| F9 | Total main feedwater flow (MGR, with 0.2 % blowdown) | 17.99 × 10⁶ lb/hr | 2266.7 kg/s | Ch10 Table 10.1-1 |
| F10 | Downcomer / economizer feedwater flow (MGR) | 17.99 × 10⁵ / 16.19 × 10⁶ lb/hr | 226.7 / 2039.9 kg/s | Ch10 Table 10.1-1 |
| F11 | Main steam conditions at the SG steam nozzle outlets | 992 psia / 543.6 °F | 6.840 MPa / 557.37 K | Ch10 Table 10.1-1 |
| F12 | Overall heat transfer coefficient, evaporator / economizer | 1,328 / 589 Btu/hr-ft²-°F | 7.541 / 3.344 kW/(m² K) | Ch5 Table 5.4.2-1 |
| F13 | Moisture carryover, maximum; continuous blowdown | 0.25 % by weight; 0.2 % of steam flow | — | Ch5 Table 5.4.2-1 |

Geometry given with these values (model inputs, Ch5 Table 5.4.2-1): 13,102 tubes per SG, average active tube length 63.62 ft (19.391 m), heat transfer area per SG 163,670 ft² (15,205 m²), tube outside diameter 0.75 in (19.05 mm), nominal wall 0.042 in (1.0668 mm).

Steam generator level: the DCD tables read give no nominal full-power level in percent. Ch15 Table 15.0-3 gives only the analysis limits (low 40.7 % wide range, high 95.0 % narrow range). The inventory F7 is the target; the level is the free parameter (§4).

### 2.7 Volumes (Ch5 Table 5.1.1-3, p. 5.1-8; at 70 °F)

| ID | Component | DCD value | SI |
|---|---|---|---|
| G1 | Reactor vessel | 5,808.7 ft³ | 164.48 m³ |
| G2 | Steam generator primary side, each, no tube plugging | 3,065.7 ft³ | 86.81 m³ |
| G3 | Reactor coolant pump, each | 115 ft³ | 3.26 m³ |
| G4 | Pressurizer | 2,400 ft³ | 67.96 m³ |
| G5 | Hot leg, each | 135.6 ft³ | 3.84 m³ |
| G6 | Cold leg, each | 219.9 ft³ | 6.23 m³ |
| G7 | Surge line (nominal) | 41.2 ft³ | 1.17 m³ |
| G8 | RCS water volume with pressurizer (Ch5 Table 5.1.1-1) | 16,011 ft³ | 453.4 m³ |

### 2.8 Fuel temperatures

The DCD gives no core-average fuel temperature at nominal power in the tables read. It gives hot-rod values only:

- UO₂ maximum steady-state temperature of the rod with minimum DNBR: 3,114 °F (1,712 °C) at a maximum linear heat rate of 12.8 kW/ft (Ch4 Table 4.4-1, p. 4.4-31).
- At the peak linear heat generation rate of 15.0 kW/ft used in the small-break analysis: fuel centerline 3,568 °F (1,965 °C), fuel average 2,192 °F (1,200 °C), gap conductance 2,107 Btu/hr-ft²-°F (Ch15 Table 15.6.5-6, p. 15.6-70).

These depend on gap conductance and burnup models that the DCD does not publish. They are reported, not gated (§4).

## 3. Consistency of the reference state

The published values were checked against each other with IAPWS-IF97 (script-level check with the `iapws` Python package, not part of the repository).

| Check | Result |
|---|---|
| Loop heat from A9 and the enthalpy difference h(615 °F) − h(555 °F) at 2,250 psia | 3991 MW, against A2 = 4000 MW (−0.22 %) |
| Same, with A4 and A5 moved by their rounding of ±0.5 °F | 3924 MW to 4059 MW (±1.7 %) |
| A1 divided by A12 | 195.6 kJ/kg, equal to A8 |
| h(617 °F) − h(555 °F) at 2,250 psia | 197.1 kJ/kg, 0.8 % above A8; 616.5 °F reproduces A8 |
| Volumetric flow of A9 at 555 °F and 2,250 psia | 446,700 gpm, against A10 = 446,300 gpm (+0.09 %) |
| SG duty from F5, F6, F4 with 0.25 % moisture and 0.2 % blowdown | 2000.3 MW, against F1 = 2001.7 MW (−0.07 %) |
| Saturation pressure at E2 | 2,248 psia, against E1 = 2,250 psia |
| 2 × F1 against A2 | 4003 MW against 4000 MW (+0.08 %) |

Conclusion: the DCD state is self-consistent to about 0.2 % in the energy balances, but a temperature printed to 1 °F carries a rounding of ±0.5 °F, which is ±0.8 % of the 60 °F core temperature rise. The tolerance below therefore includes the rounding of the published value.

## 4. Acceptance metric (decision D21)

### 4.1 Classes

Every quantity belongs to exactly one class.

- **I, input.** Imposed on the model. Not compared.
- **C, calibrated.** The target is met by adjusting one named free parameter that the DCD does not publish. The solver enforces the target as an equation. The calibrated parameter value is reported and must be physically admissible: finite and inside the interval declared for it (form loss $K\ge0$, fouling resistance $R\ge0$, heat transfer coefficient $h>0$, downcomer level inside the downcomer of the model; D28). The target itself must pass §4.2, because it is an equation of the solved system; a class C quantity that does not pass fails the gate. A calibrated quantity is not a prediction and is not counted in the 1 % claim.
- **P, predicted.** Computed by the model with no parameter adjusted for it. These are the quantities the 1 % claim is about.
- **G, geometry check.** A property of the nodalization, compared before any flow solution.
- **R, reported.** Printed next to the DCD value, with the difference, but not gated. Used where the DCD value depends on unpublished data or is inconsistent in the DCD.

The number of calibrated parameters equals the number of class C targets. No other parameter may be tuned to improve a class P result; any such change moves the affected quantity to class C in this file, by a recorded decision.

### 4.2 Error and tolerance

For a quantity with model value $x$, reference value $x_\mathrm{ref}$ and scale $s$:

$$e = \frac{|x - x_\mathrm{ref}|}{s}.$$

The quantity passes if $e < 0.01$ or $|x - x_\mathrm{ref}| \le r$, where $r$ is half the last printed digit of the DCD value in the unit taken as reference (§1). The second condition exists because a model cannot be required to match a number more closely than it was printed.

Scales:

| Kind of quantity | Scale $s$ | Reason |
|---|---|---|
| Flow, power, heat rate, enthalpy rise, velocity, heat flux, mass, volume | $\lvert x_\mathrm{ref}\rvert$ | Ratio quantities |
| Any temperature | Core temperature rise A5 − A4 = 60 °F (33.33 K) | 1 % of an absolute temperature is 5.6 K and would pass any model; the loop temperature rise is the natural scale |
| Pressure in the reactor coolant system (A3, B1–B7, E1) | Pump pressure rise B4 − B3 = 110 psi (758 kPa) | 1 % of the absolute pressure is 22.5 psi, a fifth of the whole loop pressure drop |
| Secondary pressure (F4, F11) | none | Class I and R only; the difference is printed, no error in percent. A scale is set by a recorded decision if one of them becomes class P (D28) |
| Pressure loss of a segment | The loss itself | Ratio quantity |

Resulting tolerances for the main quantities: temperatures 0.6 °F (0.33 K); process-point pressures 5 psi (34.5 kPa), set by the rounding, since 1 % of the scale is 1.1 psi; mass flows 1 %.

The comparison uses the converged steady state (§4.4). Values are taken at the locations of the DCD data points; a "midpoint" is the middle of the flow path through the component.

### 4.3 Classification

M1 is the primary-side gate with the steam generator secondary as a boundary condition. M2 is the full gate with the boiling secondary side and the two-phase pressurizer. "—" means not applicable at that gate.

| Quantity | IDs | M1 | M2 | Free parameter (class C) |
|---|---|---|---|---|
| Core thermal power | A1 | I | I | |
| Pressurizer pressure | A3, B1 (pressure), E1 | I | I | |
| Pump speed | D3 | I | I | |
| Axial power shape (§5, assumption U9), energy deposition fraction | A20 | I | I | |
| Feedwater temperature | F6 | — | I | |
| SG steam dome pressure | F4 | I (sink temperature = saturation at F4) | I | |
| Pressurizer water volume | E4 | — | I | |
| Blowdown and moisture fractions, downcomer/economizer split | F10, F13 | — | I | |
| RCS mass flow | A9 | C | C | Primary-side form loss of the steam generators (same value in both), half at the tube inlet and half at the tube outlet |
| Core bypass fraction | A11 (3.0 %) | C | C | Form loss of the bypass path; K/A² is reported |
| Vessel segment pressure losses | C1–C4 | C | C | One form loss per segment; the equation is on the irrecoverable loss (friction plus form loss) |
| Cold leg temperature | A4, F2 (outlet), B3/B4 (temperature) | C | C | M1: secondary-side heat transfer coefficient. M2: tube fouling resistance |
| SG secondary inventory | F7 | — | C | Downcomer water level |
| Hot leg temperature | A5, B6, F2 (inlet) | P | P | |
| Average temperature, SG midpoint temperature | A6, B2, B7 | P | P | |
| Core-exit average temperature | A7 | P | P | |
| Average core enthalpy rise | A8 | P | P | |
| Reactor vessel midpoint temperature and pressure | B5 | R | R | Depends on where "midpoint" is taken and, for the pressure, on the static or total convention (D23) |
| Core mass flow | A12 | P | P | Follows from A9 and A11 |
| Loop mass flows | A14, A15, F3 | P | P | |
| Volumetric flows | A10, A13, B2–B7 | P | P | |
| Core mass velocity, velocity, heat flux, linear heat rate | A16–A19 | P | P | |
| Vessel total pressure loss | C5 | P | P | Sum of C1–C4, checks the summation only |
| Pump outlet and hot leg pressures | B4, B6 | P | P | Static pressure at the pipe centreline |
| Pump pressure rise | B4 − B3 | R | R | Set by the head of an assumed curve shape at 91.7 % of rated flow (D23) |
| Steam generator midpoint and pump suction pressures | B2, B3, B7 | R | R | Downstream of the hot leg the model dissipates the pump head that the DCD loss budget does not contain (D23) |
| SG heat transfer rate | F1 | P | P | |
| Steam flow per SG | F5 | R (computed from F1, F4, F6 by energy balance) | P | |
| Feedwater and total steam flows | F8, F9 | — | P | |
| Pressurizer temperature | E2 | — | P | |
| Net heat addition from pumps | A2 − A1 = 17 MW | R | R | Includes losses the DCD does not itemize |
| Pump heat input | D7 = 24.6 MW | R | R | The model value is the shaft power, with an assumed efficiency (U5) |
| Steam generator form loss against a handbook estimate; bypass K/A²; recirculation ratio (M2) | — | R | R | No DCD value; reported to show what the calibration absorbed |
| Pressurizer steam volume, level | E5, E6 | — | R | E3–E5 are inconsistent by 1.3 %; E6 is a figure reading |
| Steam nozzle outlet conditions | F11 | — | R | Needs separator and dryer losses, not published |
| Overall heat transfer coefficients | F12 | R | R | |
| Pump power | D4 | R | R | Rating, not an operating value |
| Fuel temperatures | §2.8 | R | R | |
| Component and system volumes | G1–G8 | G | G | G1 and G2 are met by construction (U7) and test nothing |
| Design thermal power including pump heat | A2 | R | R | Only the difference A2 − A1 is used (D28) |
| Core bypass flow, best estimate | A11 (2.4 %) | R | R | The calibration target is the design maximum (D28) |
| Pump rated head and rated flow | D1, D2 | I | I | The homologous model passes through the rated point by construction (D23, D28) |
| Pump rotating inertia | D5 | I | I | Transient datum (D28) |
| Pump rated suction temperature | D6 | I | I | Defines the density of the rated point; the model suction temperature is B3 (D28) |
| Pressurizer internal free volume | E3 | — | R | Inconsistent with E4 + E5 by 1.3 % (D28) |
| Initial level range of the safety analyses | E7 | — | R | Not a value of this state (D28) |
| Geometry given with §2.1 and §2.6 | — | I | I | Model inputs (D28) |

Remarks on the classification.

- The DCD does not publish loss coefficients, so the hydraulic resistances cannot be predicted from public data. The flow and the vessel pressure losses are therefore calibrated. By D23 the pump pressure rise is not a prediction either, because the DCD publishes one point of the pump curve and the reference state is not at that point (§2.4). The hydraulic predictions that remain are the pressures at the pump outlet and in the hot leg, which follow from the pressurizer pressure, the liquid column, the calibrated vessel losses, the friction of the discharge leg and the density.
- The loop momentum balance is determined: the pump head is a function of the flow at the input speed, the flow target is met by the steam generator form loss, and no other free parameter acts on the balance. The steam generator form loss therefore also absorbs the difference between the assumed pump head and the DCD loss budget, and is expected to exceed a handbook estimate.
- The cold leg temperature depends on the tube fouling and on boiling heat transfer to a few percent of the overall coefficient: with a log-mean temperature difference near 17 K and a cold-end pinch near 6 K, 0.33 K in the cold leg temperature corresponds to roughly 2 % to 3 % in the overall coefficient. No correlation set predicts that without adjustment, so the cold leg temperature is calibrated with one resistance. The hot leg and average temperatures are then predictions of the energy balance, the equation of state and the flow split.
- At M1 the steam flow is not a model result, because the secondary side is a boundary condition. It is computed from the predicted heat rate and reported.

### 4.4 Steady state and steadiness

The compared state must satisfy both conditions.

1. It is a root of the steady residual of the full coupled model, including the class C equations, converged with the KINSOL default tolerances and the D17 scaling (PLAN.md D16, D17). No other stopping rule is used. The state is certified in the sense of D24: a solve of the steady residual, scaled at the state itself, returns at the initial guess.
2. A null transient started from it with the transient space-time solver, with all controllers and class C parameters frozen, keeps every class P and class C quantity within one tenth of its tolerance for a duration of ten times the longest of: the loop transit time (RCS water volume without pressurizer divided by A10, about 15 s), the fuel rod thermal time constant of the model, and at M2 the SG secondary residence time (F7 divided by F5, about 87 s). The slab size is the smallest element transit time of the state, $\Delta t_c=\min_e\Delta s_e/\max_k\lvert u_k\rvert_e$ over the elements with flow; the result states $\Delta t_c$, the time degree $N_t$ and the largest real growth rate the test can see, $z^*_{N_t}/\Delta t_c$ (D26).

Both conditions are judged from what the driver writes to the result file: the certificate status with its figures, and for the null transient the duration, the slab size and the largest drift of every class P and class C quantity. A gate verdict without this evidence is a fail (D28).

### 4.5 The claim

"stdg matches the APR1400 DCD steady state to better than 1 %" means: at gate M2, every class P and class G quantity of §4.3 passes §4.2, every class C target passes §4.2 and its parameter is admissible and reported, §4.4 holds, and the sensitivity rule of §5 has been applied. Every statement of the claim lists the calibrated parameters and says that the hydraulic resistances, the pump pressure rise and the pressures between the hot leg and the pump are not predicted (D23). At M1 the same statement is made for the M1 column only and must be worded "primary side, with the secondary side imposed and the walls in their steady limit" (D69, ADR 0069: the fuel rods and the steam generator tube walls enter the M1 solve in their steady limit; the M1 null transient does not test their thermal inertia).

A failure of a class P quantity is recorded with its value in the gate report. It is not removed from the table and its class is not changed to make the gate pass, except by a recorded decision that states the physical reason.

## 5. Assumptions for unpublished data (decision D23)

An assumption is a value that the DCD does not publish and that is not calibrated. The decisions behind this list, with the evidence and the rejected alternatives, are in ADR 0023. U4 was amended and U30 to U33 were added by D31, D32 and D36 (ADRs 0031, 0032, 0036); U31 was extended to the secondary side of the steam generator by D73 (ADR 0073); U34 and U35 were added by D70 (ADR 0070); the numbers U12 to U29 are left free for a parallel batch of decisions.

| ID | Assumption | Value | Range for the sensitivity test |
|---|---|---|---|
| U1 | Layout; surge nozzle position; pressure boundary at M1 | Pipes in a vertical plane with tabulated lengths and elevations; nozzle at mid-length of the Loop 2 hot leg; pressurizer pressure applied at the liquid level 14.14 m above a stagnant column of saturated liquid | Nozzle at either end of the hot leg |
| U2 | Wall roughness | Steam generator tubes and fuel rods smooth; reactor coolant pipes 0.05 mm (assumed, no source read) | 0 to 0.1 mm |
| U3 | Pipe bends | ζ = A₁B₁ plus bend friction, Idel'chik Diagram 6-2 (ADAMS ML12209A041), B₁ = 0.171 at R/D = 1.5; hot leg one 35° elbow; suction leg two 90°, one 50° and one 44°10′ elbow; discharge leg none | One 44°10′ elbow moved to the discharge leg; ζ ± 50 % |
| U4 | Pump curve shape (amended by D31, ADR 0031) | Homologous tables of Veloso and de Mattos, INAC 2015 (generic PWR pump; origin and specific speed not stated by the source; not APR1400 data), through the rated point D1–D3; read from a user-supplied file that is not in the repository, with its SHA-256 in the gate report | Head ratio at the operating flow from 1 (flat characteristic) to 1 + 2(h − 1), h the value of the set (1.074: 1.000 to 1.148); torque ratio moved by the same factor |
| U5 | Pump rated efficiency (hydraulic power over shaft power) | 0.825, from the rated hydraulic power 6.15 MW and the rated brake horsepower D4 | 0.75 to 0.90 |
| U6 | Bypass channel | Lower plenum to upper plenum, unheated, flow area 3 % of the core flow area | Area × 0.5 and × 2 |
| U7 | Volumes the DCD does not itemize | Vessel: 65.3 m³ assigned to the elevation gaps of Ch4 Table 4.4-8 (−6.28 to −5.36 m, −1.55 to −0.83 m, 0.58 to 3.87 m) in proportion to their height. Steam generator: 1.39 m³ added to the plenums. Surge line area 0.0520 m² | Not varied; no steady-state quantity depends on it |
| U8 | Steam generator secondary side | M1: uniform sink at the saturation temperature of F4 over the active length. M2: one riser channel with the bundle flow area from the tube pitch, assumed downcomer, separator and dome sizes, one assumed loss coefficient for the recirculation loop, economizer not resolved | M2: loop loss coefficient × 0.5 and × 2; downcomer area × 0.5 and × 2 |
| U9 | Axial power shape | q′(z)/q̄′ = 1.26 cos(2.3003 (z/L − ½)), L = 3.81 m; 2.5 % of the power deposited in the core coolant with the same shape, none in the bypass | Uniform shape |
| U10 | Equivalent U-tube | Flow path 20.7 m, apex 11.54 m: two legs of 7.98 m and a semicircle of radius 1.507 m; heated length 19.391 m | Not varied |
| U11 | DCD inconsistencies | Core flow area 5.825 m²; steam nozzle inside diameter 0.72662 m; secondary inventory 98,895 kg | Not varied |
| U30 | Steam generator tube wall conductivity (D32, ADR 0032) | Alloy 690 series of `stdg::heat`, linear fit to the manufacturer datasheet SMC-079 (17.3 W/(m K) at 300 °C) | ± 5 % |
| U31 | Single-phase convection correlation (D32, ADR 0032; extended to the secondary side by D73, ADR 0073) | Dittus–Boelter, exponent 0.4 on the fuel rods and on the secondary side of the steam generator tubes (both phase channels, h_c,1 and h_c,2, at the phase velocity and with the hydraulic diameter of the bundle channel), 0.3 on their primary side; laminar value 48/11 and transition bounds 2300 and 10⁴; multiplier 1. No pitch-to-diameter factor (none read; its effect is inside the calibrated fouling resistance); 48/11 is the circular-tube value and matters only near zero flow | Gnielinski on all surfaces together, with the friction factor of D33 for a smooth wall |
| U32 | Fuel rod gap conductance (D32, ADR 0032) | Constant; the DCD value if Chapter 4 publishes one, otherwise an assumed value named in the gate report | × 0.5 and × 2; affects reported fuel temperatures only |
| U33 | Two-phase wall friction multiplier Φ in the steam generator bundle, M2 (D36, ADR 0036) | 1 | 1 to 2 |
| U34 | Temperature of the stagnant surge line, M1 (D70, ADR 0070) | Class I input: the surge line carries no flow in the steady state, so its temperature is not determined by the steady equations (T8 Prop. 3.4, Remark 3.5); declared equal to the reservoir temperature at its upper end, the saturation temperature at A3, 618.01 K. No public figure was read; the value is judgement of ADR 0070 | A4 to the saturation temperature at A3: 563.71 K to 618.01 K. It acts on class P quantities only through the weight of the surge column on the hot-leg pressure |
| U35 | Temperature of the stagnant upper-head stub UHP and the dead-end volume UH, M1 (D70, ADR 0070) | Class I input, for the same reason as U34: the DCD hot-leg temperature A5, 597.04 K. No public figure was read; the value is judgement of ADR 0070 | A4 to the saturation temperature at A3: 563.71 K to 618.01 K |

Sensitivity rule. The gate report shows, for each assumption with a range, the change of every class P quantity when the assumption is moved across its range. A class P quantity that moves by more than half its tolerance depends on the assumption and not on the model; it is moved to class R by a recorded decision before the gate is evaluated. An assumption is not changed after a gate result is known, except by a recorded decision.

Expected sizes, from hand estimates made for D23 (not model results): one 30 in elbow is about 1.3 psi; the hot leg velocity head is 14.9 psi and that of the 30 in legs 12.9 psi; the liquid column between the pressurizer level and the hot leg is about 12 psi; the pump efficiency range moves the steam generator heat rate by about 0.1 %.
