# Pump data

| File | Content |
|---|---|
| `veloso2015_pwr_homologous.txt` | Eight-octant homologous head (HAN … HVR) and torque (BAN … BVR) tables of a "typical" PWR main coolant pump |

## Provenance of `veloso2015_pwr_homologous.txt`

- **Source.** M. A. Veloso, J. R. L. de Mattos, "Parametric representation of centrifugal pump homologous curves", 2015 International Nuclear Atlantic Conference (INAC 2015), São Paulo, ISBN 978-85-99141-06-9. Table 1 (head) and Table 2 (torque). Open access through the IAEA INIS repository, record `5pfwy-x9034` (https://inis.iaea.org/records/5pfwy-x9034). Read on 2026-12-16.
- **What the source says about the data.** "Typical homologous head and torque curves for a centrifugal pump of the type used in primary coolant loops of a pressurized water reactor". The paper does not name the pump, the manufacturer or where the tables come from. **Not APR1400 data**: no APR1400-specific homologous curves were found in public documents.
- **Processing.** Transcribed unchanged, 11 points per octant at abscissa steps of 0.1. Table 2 uses decimal commas; they are written as points. Nothing else is changed.
- **Checks.** Values at the shared octant boundaries agree exactly (for example HAN(0) = HAD(0) = 1.460 and BAT(1) = BVT(1) = 0.310); `test_pump_curves` checks this. With the Suter form, W_H(π/4) = W_B(π/4) = 1/2 (the rated point). The second-law admissibility condition of T6 Prop. 8.2(b) holds for a rated efficiency η_R in about [0.55, 0.99], measured on the degree-128 fit (`test_pump_curves` prints the minimum).
- **Licence and terms.** The paper is distributed openly through INIS. The tables are numerical measurement-type data. Whether bundling them is compatible with the repository's MIT licence has not been confirmed with the authors; this is listed under "Decisions requested" in the WP-PUMP pull request.
- **Not used:** curves of RELAP5/MOD3 (NUREG/CR-5535; Semiscale MOD-1, Bingham, Westinghouse built-in data). The NRC copies found (ADAMS ML110380261, ML110330252) show these as figures in the search excerpts. The values were not read and are not used.
