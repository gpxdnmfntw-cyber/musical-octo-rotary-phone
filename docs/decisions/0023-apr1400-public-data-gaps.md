# 0023. APR1400 public-data gaps: modelling assumptions and their effect on the 1 % claim

Status: Accepted

Source: PLAN.md D23, PR #98

## Context

WP-DATA (PR #98, issue #79) collected the public APR1400 data in `app/apr1400/plant.kv` and listed what the DCD does not publish. ADR 0021 defines the classes of quantities (input, calibrated, predicted, geometry check, reported) and requires a recorded decision for every change of class. This record decides, for each gap, the modelling assumption, the class of the quantities it affects, and what the 1 % claim can then say.

Sources read for this decision (text extracted on 2026-12-16; tables read in full, chapters searched by keyword):

- DCD Tier 2 Rev. 3, Chapter 4 (ADAMS ML18228A651): Tables 4.1-1, 4.4-1, 4.4-3, 4.4-4, 4.4-6, 4.4-7, 4.4-8, 4.4-9; §4.4.2.6, §4.4.2.9.1, §4.4.4.2.3, §4.4.4.5.1.
- DCD Tier 2 Rev. 3, Chapter 5 (ML18228A652): Tables 5.1.1-1, 5.1.1-2, 5.1.1-3, 5.4.1-1, 5.4.2-1, 5.4.10-1; §5.4.2, §5.4.3.2, §5.4.13.2.
- DCD Tier 2 Rev. 3, Chapter 15 (ML18228A662): Table 15.2.8-3 and §15.0.2.2.2 only.
- RELAP5/MOD3 Code Manual, NUREG/CR-5535 Vol. 2 (ML110330252): §2.3.8 only.
- I. E. Idel'chik, Handbook of Hydraulic Resistance, AEC-tr-6630, 1966 (ML12209A041): Section VI, Diagrams 6-1 and 6-2 only, from the text layer of a scanned copy.

Numbers marked "estimate" are hand calculations with IAPWS-IF97 properties made for this decision. They size effects; they are not model results.

### Evidence

**E1. The tabulated state is not a point on the pump characteristic.** The rated point is 360 ft at 121,600 gpm and 1,190 rpm (Ch5 Table 5.4.1-1). At the cold leg density this is 116.3 psi (802 kPa). The state of Ch5 Table 5.1.1-2 has 111,442 gpm per pump (91.7 % of rated) and a pump pressure rise of 110 psi, with both pressures printed to 10 psia, so between 100 and 120 psi. A head curve through the rated point reaches 110 psi at that flow only with a slope d(h)/d(ν) = +0.65 in rated units (head rising with flow), and reaches the top of the rounding band, 120 psi, only if the slope is flatter than −0.38. Note 2 of Table 5.4.1-1 says that the rated flow exceeds the design minimum flow on purpose. Ch4 §4.4.4.5.1 defines the best-estimate flow as the flow at which pump head equals loop loss and gives no value. The tabulated state is therefore a design-flow state whose pressures are not derived from the pump curve at 1,190 rpm.

**E2. The DCD pump heat is the rated hydraulic power.** Ch4 Table 4.4-9 gives "RCP heat input to RCS, 24.6 MWt". Four times ρgHQ at the rated point with the DCD inlet density 744.9 kg/m³ is 24.6 MW. The DCD gives no shaft power at the operating point and no efficiency; 10,000 hp is the motor rating and the rated brake horsepower.

**E3. No public homologous table was found.** NUREG/CR-5535 Vol. 2 §2.3.8.3 states that RELAP5 has built-in single-phase homologous data for a Bingham pump of specific speed 4,200 and a Westinghouse pump of specific speed 5,200 (rpm, gpm, ft), stored in the source code, and shows the Semiscale MOD-1 curves as figures only. The same section states that data may be transferred only to a pump of the same specific speed. The APR1400 rated point gives a specific speed of 5,020. The numerical tables were not found in a document that was read.

**E4. Vessel losses are irrecoverable losses at the target state.** Ch4 §4.4.2.6.2 and §4.4.2.9.1: the losses of Table 4.4-4 are irrecoverable losses, best estimate, at design minimum flow, with a stated two-standard-deviation uncertainty of about ±10 %. The DCD gives no loss for the steam generator primary side or the piping.

**E5. Size of the unpublished loop losses (estimate).** Velocity head: 14.9 psi in the hot leg, 12.9 psi in the 30 in legs. Tube friction with a smooth-wall friction factor: about 20 psi. With handbook-order entrance, exit and nozzle losses the steam generator is about 40 psi and the piping about 10 psi, which with the 59.7 psi of the vessel gives about 110 psi. The DCD loss budget is therefore plausible at design flow, and the pump at rated speed supplies at least 6 psi more than this budget.

**E6. Process-point pressures are sensitive to convention.** Between the hot leg and the core the velocity head changes by about 14 psi and the elevation head by about 3 psi; the U-tube apex is 11.5 m above the nozzles (about 11 psi). The tolerance of ADR 0021 for these pressures is 5 psi. The DCD does not say whether the values are static or total pressures or at which elevation a "midpoint" lies. In the pipes at nozzle elevation (hot leg, pump outlet) the velocity heads differ by 2 psi only.

**E7. Core flow area.** Table 4.1-1 gives 5.825 m² (62.7 ft²) and Table 4.4-1 gives 5.83 m² (62.7 ft²) for the APR1400. Table 4.4-8 gives 5.65 m² (60.8 ft²) for the active core; this is the System 80+ value of Table 4.4-1, in both units. Core flow divided by the tabulated mass velocity is 5.82 m².

**E8. Steam generator.** With a uniform sink at the saturation temperature of 1,000 psia (544.65 °F), the log-mean temperature difference is 17.39 K and the duty of 2001.7 MW over 15,205 m² needs an overall coefficient of 7.57 kW/(m² K). The DCD evaporator value is 7.541 kW/(m² K). The 89,721 kg of Ch15 Table 15.2.8-3 is the initial liquid mass of a feedwater line break dose analysis at 4,062.66 MWt; the 98,895 kg of Ch5 Table 5.4.2-1 is the inventory at normal level and full power.

**E9. Volumes.** The vessel regions of Table 4.4-8 sum to 99.2 m³ of 164.48 m³. The table leaves elevation gaps between the lower plenum and the core (−6.28 to −5.36 m), between the core and the outlet plenum (−1.55 to −0.83 m) and between the outlet plenum and the top head (0.58 to 3.87 m). The steam generator plenums and tubes sum to 85.42 m³ of 86.81 m³. The surge line area printed as 0.05 m² (0.56 ft²) times its length gives 1.12 m³ of 1.17 m³; the ft² value gives 1.17 m³.

**E10. Axial power shape.** Ch4 §4.4.2.2 uses a "1.26 peaked axial power distribution" (Figure 4.4-3, "Typical Axial Power Distribution") for the DNBR evaluation. No table of the shape is given.

## Decision

### 1. Layout

Each pipe keeps its tabulated length and elevations and is laid out in a vertical plane. The plan layout does not enter a one-dimensional model. The surge nozzle is at mid-length of the Loop 2 hot leg; the pressure varies by less than 1 psi along the hot leg (estimate), so the position does not matter for the steady state. At M1 the pressure boundary is the pressurizer pressure applied at the full-power liquid level (14.14 m), with the liquid column of the pressurizer and the surge line modelled as stagnant saturated liquid.

### 2. Hydraulic resistances

- Wall friction is computed in every pipe, tube and channel from the WP-FRIC correlation. Steam generator tubes and fuel rods are hydraulically smooth (the DCD itself uses a smooth-rod friction factor for the core, §4.4.4.2.3). The roughness of the reactor coolant pipes is an assumption (U2).
- Pipe bends are computed, not lumped: ζ = A₁B₁C₁ plus the friction of the bend length, with B₁ = 0.21 (R/D)^(−1/2), C₁ = 1 for a circular section and A₁(δ) from the table of Idel'chik Diagram 6-2 (A₁ = 1 at 90°, 0.60 at 45°, 0.45 at 30°). All elbows of Ch4 Table 4.4-6 have R/D = 1.5, so B₁ = 0.171. These values were read from the text layer of a scan; WP-S1 confirms them against the page image, and the roughness factor of the same diagram, before use. The four 30 in elbows per pump are assigned to the suction leg; the discharge leg is straight (U3).
- Vessel: one calibrated form loss per segment C1 to C4, as in ADR 0021. The calibration equation is on the irrecoverable loss of the segment (computed friction plus form loss), not on the static pressure difference. Positions: C1 at the inlet nozzle to downcomer junction; C2 at the core inlet; C3 distributed uniformly over the active length; C4 at the outlet nozzle junction. The vessel nozzle losses are inside C1 and C4.
- Steam generator: one calibrated coefficient per ADR 0021, the same in both steam generators, applied half at the tube inlet and half at the tube outlet and referred to the tube flow area. It contains the plenum, tube entrance and exit, and nozzle losses. It also absorbs the difference between the assumed pump head and the DCD loss budget (E1, E5). Its value is reported next to a handbook estimate of the steam generator losses.

### 3. Reactor coolant pump

- The pump is a homologous model through the published rated point at the published speed. The curve shape is a generic public set whose source specific speed is the closest available to 5,020 and whose table WP-PUMP has read; the set is named in the gate report. The head characteristic of the set must fall with flow at the operating point.
- The pump pressure rise B4 − B3 is not a prediction: at fixed speed the steady state uses one number of the pump, its head at 91.7 % of rated flow, and that number is fixed by an unpublished curve shape. It cannot be calibrated either: meeting 110 psi with a curve through the rated point needs a rising characteristic, which is not admissible (E1). B4 − B3 moves from predicted to reported.
- The loop stays determined: the pump head is a function of the flow at the input speed, the flow target is met by the steam generator coefficient, and no second parameter acts on the loop momentum balance. A quadratic curve through the rated point and the DCD operating point is rejected (rising head). A constant pressure rise is rejected (no curve, and it is the rated value at a flow that is not the rated flow).
- Pump heat: the fluid receives the shaft power of the model. The rated efficiency is an assumption (U5). The DCD value of 24.6 MW is added to the reported quantities.

### 4. Process-point pressures

- Pump outlet (B4) and hot leg (B6) stay predicted. They are compared as static pressures at the pipe centreline. They follow from the pressurizer pressure, the liquid column, the calibrated vessel losses, the computed friction of the discharge leg and the equation of state; none of them depends on the pump curve.
- Steam generator midpoints (B2, B7) and pump suction (B3) move to reported: they lie between the hot leg and the pump, where the model dissipates the pump head that the DCD loss budget does not contain, and the midpoint value depends on how the lumped coefficient is split and on the elevation convention (E6).
- Reactor vessel midpoint pressure (B5) moves to reported, for the reason ADR 0021 gives for its temperature: location and convention are not defined, and each choice moves the value by more than the tolerance (E6).

### 5. Core bypass

One unheated bypass channel from the lower plenum to the upper plenum, parallel to the core, with a calibrated form loss (ADR 0021 unchanged) and the target 3.0 %. An imposed flow split is rejected: it is the same steady state, but it is not a flow path and cannot be used in a transient. The flow area is an assumption (U6); only K/A² is identified and that is the value reported.

### 6. Vessel and component volumes

- The 65.3 m³ of the vessel that Table 4.4-8 does not itemize is assigned to the three elevation gaps of E9 in proportion to their height, as volume without added resistance. The 1.39 m³ missing in the steam generator is added to the plenums. The surge line area is 0.0520 m² (the ft² value).
- G1 and G2 are then met by construction and test nothing; they stay in class G with that remark.

### 7. Steam generator secondary side

- M1: uniform sink temperature equal to the saturation temperature at the dome pressure F4, over the active tube length, with one uniform secondary heat transfer coefficient as the calibrated parameter for the cold leg temperature (ADR 0021 unchanged). The implied overall coefficient is reported against F12 (E8).
- M2: one boiling riser channel over the whole tube bundle, a downcomer, a separator node and a dome. The bundle flow area is derived from the public tube pitch and diameter. Downcomer, separator and dome sizes and the loss coefficient of the recirculation loop are assumptions (U8); the recirculation ratio is reported. The economizer is not resolved at first. Calibrations as in ADR 0021: fouling resistance for the cold leg temperature, downcomer level for the inventory F7.
- If the fouling resistance comes out negative, the economizer is resolved (two riser channels with the feedwater split of Ch10 Table 10.1-1) by a recorded decision. The margin is small by estimate: with a single-phase tube-side correlation and an assumed wall conductivity of 17.5 W/(m K), neither taken from a source read for this decision, the required overall coefficient is about three quarters of the coefficient of tube-side film and wall alone, which leaves a boiling coefficient near 30 kW/(m² K) with no fouling.

### 8. Tube shape

One equivalent U-tube with the flow path length 20.7 m and the apex at 11.54 m: two straight legs of 7.98 m and a semicircular bend of radius 1.507 m. The heated length is 19.391 m; the remaining 1.31 m, split between the two ends, is the tubesheet and is unheated. The bend loss is inside the steam generator coefficient.

### 9. Power distribution

- Average channel only (ADR 0022). The radial factors are not used. Hot-rod values stay reported.
- Axial shape: chopped cosine, q′(z)/q̄′ = 1.26 cos(2.3003 (z/L − ½)) on the active length L = 3.81 m. Its mean is 1, its peak 1.26 and its end value 0.514.
- 97.5 % of the power is deposited in the fuel rods and 2.5 % directly in the coolant of the core channel, with the same shape. Nothing is deposited in the bypass.
- No class P quantity depends on the axial shape; it enters the fuel temperatures and the vessel midpoint values, which are reported.

### 10. DCD inconsistencies

| Item | Value used | Reason |
|---|---|---|
| Core flow area | 5.825 m² | E7 |
| Steam nozzle inside diameter | 0.72662 m | Given with four digits in Ch5 §5.4.13.2 with the flow restrictor; 28 in in Table 5.4.2-1 is a nominal size. Used only for F11, which is reported |
| Steam generator secondary mass | 98,895 kg (F7) | E8 |
| Vessel cladding thickness | 3.18 mm | 1/8 in; not used by the model |
| Process-point B6 volumetric flow | 940,076 L/min | As in ADR 0021 |

### 11. Assumption list and sensitivity rule

Assumptions are values the DCD does not publish and that are not calibrated. They are listed in `app/apr1400/validation/steady-state.md` §5 with a range. The gate report shows, for each assumption, the change of every class P quantity when the assumption is moved across its range. If a class P quantity moves by more than half its tolerance, it depends on the assumption and not on the model, and it is moved to class R by a recorded decision before the gate is evaluated. No assumption is changed after a gate result is known, except by a recorded decision.

## Alternatives considered

- **Pump pressure rise calibrated with a head multiplier.** Two parameters (multiplier, steam generator coefficient) for two targets (110 psi, flow) is a determined system. Rejected: the multiplier would be below 0.95 and the model would no longer pass through the published rated point, to match a number that the DCD prints to ±10 psi.
- **Pump head free for the flow target, all loop losses from handbooks.** The pump rise would then be a prediction of the loss budget. Rejected: the handbook losses of the steam generator plenums carry an uncertainty of several psi, more than the tolerance, so the result would depend on the handbook values chosen.
- **Pump speed as the free parameter for the flow.** Rejected: the speed is published.
- **All loop fittings lumped in the steam generator coefficient.** Equivalent for the flow. Rejected because the discharge leg lies between two predicted pressures, and because a computed remainder can be compared with a handbook estimate.
- **All process-point pressures reported.** Rejected: B4 and B6 are well defined and test the liquid column, the summation of the calibrated losses and the density.
- **Best-estimate bypass of 2.4 %.** Rejected: the tabulated core flow is 97.0 % of the vessel flow.
- **A flat or a bottom-peaked axial shape.** No published basis. The cosine with the published peak is smooth, which the Chebyshev representation needs (D15).
- **Core flow area 5.65 m².** Rejected by E7.

## Consequences

- Calibration count at M1: seven parameters (steam generator coefficient, bypass coefficient, four vessel coefficients, secondary heat transfer coefficient) for seven targets (A9, A11, C1 to C4, A4). At M2: eight for eight (fouling resistance instead of the secondary coefficient, plus level for F7). The pump adds no parameter.
- The hydraulic part of the 1 % claim is narrower than ADR 0021 assumed. Predicted: the hot leg and pump outlet pressures, the vessel total loss as a sum, the flow split between core and bypass by mass balance, the loop symmetry, and all volumetric flows and velocities through the density. Not predicted: every resistance, the pump pressure rise, and the pressures between the hot leg and the pump. Every statement of the claim says so.
- The thermal part of the claim is unchanged: hot leg, average and core-exit temperatures, enthalpy rise, heat rates, and at M2 the steam and feedwater flows and the pressurizer temperature.
- The steam generator coefficient will be larger than a handbook estimate, because it absorbs the pump margin. This is expected and is reported, not corrected.
- WP-PUMP must find a tabulated homologous set in a source it reads; until then the pump is a risk for M1. WP-S1 confirms the bend coefficients against the page image.
- WP-DATA is asked to correct the items of the review on PR #98.
- The elbow assignment (U3) changes the pump outlet pressure by about 1.3 psi per elbow (estimate), a quarter of its tolerance.
