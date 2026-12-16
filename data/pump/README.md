# Pump data

This directory holds no data file. The INAC 2015 homologous tables are third-party data without stated terms of use; under D30 and D31 (ADR 0030, ADR 0031) they are not committed, and the code reads them from a path that the user supplies. This README gives the citation, the transcription instructions, the file format and the SHA-256 of a correct transcription.

## Source

- **Citation.** M. A. Veloso, J. R. L. de Mattos, "Parametric representation of centrifugal pump homologous curves", 2015 International Nuclear Atlantic Conference (INAC 2015), São Paulo, ISBN 978-85-99141-06-9. Table 1 (head) and Table 2 (torque).
- **Record.** IAEA INIS record `5pfwy-x9034` (INIS-BR--15665), https://inis.iaea.org/records/5pfwy-x9034, open access. Read on 2026-12-16.
- **What the source says about the data.** "Typical homologous head and torque curves for a centrifugal pump of the type used in primary coolant loops of a pressurized water reactor". The paper does not name the pump, the manufacturer, the rated data or where the tables come from. **Not APR1400 data**: no APR1400-specific homologous curves were found in public documents.
- **Specific speed.** The source states none for these tables, and none can be computed from dimensionless homologous ratios. The only specific speed in the paper (81.5 in metric units) belongs to the CE/EPRI model pump of its error estimate, a different data set. D23's criterion "closest specific speed to 5,020" is therefore not claimed for this set (D31, ADR 0031 E2 and §2). The set is accepted as the M1 shape for the reasons stated there.
- **Terms of use.** See D30 (ADR 0030): open access is not a licence; a verbatim table from a source without stated terms is not committed. If a written permission of the rights holders is obtained and recorded, the file may be added.
- **Not used:** curves of RELAP5/MOD3 (NUREG/CR-5535; Semiscale MOD-1, Bingham, Westinghouse built-in data). The NRC copies found (ADAMS ML110380261, ML110330252) show these as figures in the search excerpts. The values were not read and are not used.

## Transcription

1. Take Table 1 (head) and Table 2 (torque) of the paper. Each holds eight octants with 11 points at abscissa steps of 0.1: head HAN, HVN, HAD, HVD, HAT, HVT, HAR, HVR and torque BAN, BVN, BAD, BVD, BAT, BVT, BAR, BVR; 176 values in all.
2. Copy every value unchanged. Table 2 uses decimal commas; write them as points. Do not round, rescale or smooth anything.
3. Write the abscissa as in the table: from 0.0 to 1.0 for the N and T octants, from −1.0 to 0.0 for the D and R octants, in ascending order.
4. Add one `provenance` line naming the source (it is printed in the input report).
5. Check the result: `python3 tools/pump/homologous_data.py sha256 FILE` must print the SHA-256 below. The C++ reader also checks that every octant is present and that the abscissae are ascending and in range, and `test_pump_inac` checks that the values at the shared octant boundaries agree (for example HAN(0) = HAD(0) = 1.460 and BAT(1) = BVT(1) = 0.310).

## File format

The format of `stdg::pump::read_homologous_tables` (`include/stdg/pump/homologous.hpp`):

- `#` starts a comment, to the end of the line; blank lines are ignored.
- `provenance <text>`: a provenance line. Several are concatenated.
- `octant <NAME>`: starts an octant, NAME one of the 16 names above.
- Every following non-empty line holds one point `x y` until the next `octant` line. "A" octants have x = v/a and y = h/a² (or β/a²); "V" octants have x = a/v and y = h/v² (or β/v²). Modes: N (a > 0, v ≥ 0), D (a > 0, v < 0), T (a < 0, v < 0), R (a < 0, v > 0).

Example (first lines):

```
provenance Veloso & de Mattos, INAC 2015, Tables 1-2 (IAEA INIS record 5pfwy-x9034)
octant HAN
  0.0   1.460
  0.1   1.459
```

## SHA-256 of the correct file

The hash is taken over the **normalized** file, so that comments, provenance lines, white space, line endings and the sign of zero do not matter. The normalized file lists the 16 octants in the order HAN HVN HAD HVD HAT HVT HAR HVR BAN BVN BAD BVD BAT BVT BAR BVR, each as a line `octant NAME` followed by its points in ascending abscissa written `%.1f %.3f` (−0.0 as 0.0), with LF line endings and a final newline. `tools/pump/homologous_data.py normalize FILE` prints it.

```
324524139a877c334d91d1135e2e1186feb22b80b64d7d5fe9f779f9db85f7c0
```

This is the hash of a transcription that was compared value by value against the PDF of the INIS record (all 176 values, decimal commas of Table 2 included; review of PR #114).

## Use

- **Library.** `read_homologous_tables(path)`; then `fit_table(table, M)` with M a positive multiple of 4 and no library default, and `input_report(data, M, rated, a, v)` for the input report of ADR 0031 §2, §8 and §9 (rated-point residuals, largest deviation at the table points, head and torque ratios and slopes at the operating point for M and 2M, admissibility minimum).
- **Tests.** Configure with `-DSTDG_PUMP_INAC_FILE=/path/to/file` to run `test_pump_inac` (boundary agreement, fit error and order, input report, admissible range of η_R) and `test_pump_inac_sha256`. Without it `test_pump_inac` is reported as skipped. No other test needs the file: they use the synthetic characteristic of `tests/pump/pump_cases.hpp`.
- **Measured with the correct file** (`test_pump_inac`, 2026-12-16): fit error at the table points 6.17 × 10⁻³ (head) and 3.99 × 10⁻³ (torque) at M = 128, first order in M; rated residuals below 10⁻¹⁵; at the DCD operating point (a = 1, v = 0.917) h = 1.0739, dh/dv = −0.881 (M = 128) and 1.0736, −0.886 (M = 256); admissible (T6 Prop. 8.2(b)) for η_R in [0.54, 0.99].
