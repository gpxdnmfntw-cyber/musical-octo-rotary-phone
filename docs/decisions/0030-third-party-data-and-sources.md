# 0030. Third-party data and sources: what may be bundled and what counts as read

Status: Accepted

Source: PLAN.md D30, PRs #114, #118, #119

Decision authority ruling under D20 (ADR 0020), batch B (physics and data). Numbering starts at 0030 so that it cannot collide with a parallel batch that numbers from 0025.

## Context

Three open pull requests ask the same question in different forms.

- PR #114 (WP-PUMP) bundles `data/pump/veloso2015_pwr_homologous.txt`, a transcription of Tables 1 and 2 of Veloso and de Mattos, INAC 2015, and asks whether that is compatible with the MIT licence.
- PR #118 (WP-HS) embeds 22 tabulated values of a manufacturer datasheet for alloy 690 in `materials.hpp`, and uses two heat transfer correlations whose papers were not read.
- PR #119 (WP-FRIC) uses a Colebrook constant (3.7) from a source that was not read, while the source that was read prints 3.71.

D14 says that bundled data must be public and MIT-compatible with recorded provenance. CONTRIBUTING.md adds that every data file states its licence or terms, and that data from restricted sources is read from user-supplied files. Neither says what to do when a source is openly readable but states no terms.

### Evidence

**E1. The INIS record states no licence.** Read on 2026-12-16: the record page `https://inis.iaea.org/records/5pfwy-x9034` and its metadata at `https://inis.iaea.org/api/records/5pfwy-x9034`. The record is open access (`access.status: open`). It has no rights or licence field, and its custom field `iaea:copyright` is an empty string. The creators are the two authors and the Associação Brasileira de Energia Nuclear (ABEN).

**E2. The IAEA terms do not grant redistribution of third-party material.** Read on 2026-12-16: `https://www.iaea.org/about/terms-of-use`. Two passages apply. "Non-IAEA content: This Site may include third party copyright material for which rights and permissions must be obtained from the copyright holder(s) indicated." "The data in the IAEA digital repositories and databases is provided free of charge for educational and informational use. The repositories and databases may contain data submitted by third parties, in which case the IAEA shall not be held responsible for copyright infringements related to the use of such data." The permission to adapt and reuse in products is given for IAEA content only.

**E3. The paper states no terms and no origin of the tables.** The PDF of the record (12 pages) was read in full. Its header names the conference, ABEN and ISBN 978-85-99141-06-9. It contains no licence statement. It introduces the tables as "Typical homologous head and torque curves for a centrifugal pump of the type used in primary coolant loops of a pressurized water reactor (PWR)" and gives no pump, no manufacturer, no rated data, no specific speed and no reference for them. The only specific speed in the paper (81.5 in metric units) belongs to a different data set, the 1:5-scale model of the CE/EPRI tests that the paper uses for its error estimate.

**E4. Whether a table of numbers is protected is not uniform.** It depends on the jurisdiction and on how the table was made. The project has no legal advice, and the origin of these numbers is unknown (E3), so a vendor origin cannot be excluded.

**E5. The alloy 690 values in PR #118** are ten conductivities and twelve specific heats typed from Table 3 of Special Metals publication SMC-079 into `materials.hpp`; the run-time material is a linear least-squares fit of each (two coefficients each). The datasheet is a manufacturer publication without stated reuse terms.

## Decision

### 1. Bundling rule (interpretation of D14)

1. A file of third-party data is committed only if its source states terms that allow redistribution under MIT-compatible conditions (public domain, an open licence, or a written permission that is recorded), or if this project derived it from such data. The provenance is recorded as CONTRIBUTING.md requires.
2. Open access is not a licence. A source that can be read by anyone but states no terms is treated as not redistributable.
3. A verbatim transcription of a table from such a source is not committed, in a data file or in source code. The code reads it from a path that the user supplies. The repository may contain the citation, the instructions for the transcription, the file format, the SHA-256 of the normalized file, and numbers computed from it in reports.
4. A low-order fit made by this project (a few coefficients that do not reproduce the tabulated values) of physical-property data is derived data. It may be committed with its provenance and its residual against the source. The tabulated values themselves are not embedded.
5. Formulas and constants of correlations are not data files and are not restricted by this rule. They fall under §2.

### 2. Read-source rule

1. A correlation, a constant or a material value that lies on the path of a gate (M1, M2) must have been checked in a source that the work package read: the primary source, or a secondary source that prints the formula, cited as "as printed in".
2. Until then the item is marked `not read` in code and documentation and is listed in the gate report. A gate does not close while an item on its path is `not read`.
3. Where a source that was read and a source that was not read disagree, the code follows the one that was read.
4. Bibliographic data checked in a catalogue (Crossref) do not make a text read.

### 3. Application

| Item | Ruling |
|---|---|
| INAC 2015 homologous tables (PR #114) | Not bundled (E1 to E4). User-supplied path. Details in ADR 0031 |
| Alloy 690, SMC-079 (PR #118) | The 22 tabulated values are removed from the source. The four fit coefficients, their residuals and the provenance stay (§1.4) |
| Dittus–Boelter and Gnielinski (PR #118) | `not read`. WP-HS reads a source that prints both before gate M1; an NRC code manual is acceptable as secondary source |
| Laminar–turbulent bounds 2300 and 10⁴ (PR #118) | Declared model inputs; same rule |
| Churchill 1977 and Colebrook–White (PR #119) | Read as printed in Benavides-Muñoz, Water 16 (2024) 2328, Eqs. (8), (12)–(14). Sufficient |
| Colebrook roughness constant (PR #119) | 3.71, the value in the source that was read (§2.3); revisited when Colebrook 1939 is read. Details in ADR 0033 |
| Gorenflo boiling law (PR #120) | Read as printed in NUREG/IA-0522. Sufficient |
| UO₂, Zircaloy, SS304, SS316 (PR #118) | Formulas from IAEA-TECDOC-1496 and ANL-75-55, read. Sufficient |

## Alternatives considered

- **Bundle the INAC tables as facts.** Tables of measured numbers are often not protected. Rejected: the origin of the numbers is unknown, the source grants nothing, and the cost of the alternative is one file that the user provides.
- **Bundle a high-degree Chebyshev fit of the INAC tables instead of the tables.** Rejected: a degree-128 fit reproduces the table to 6 × 10⁻³ and is the table in another form.
- **Ask the authors for permission.** Not rejected. If a written permission is obtained and recorded, §1.1 allows the file. The decision does not wait for it.
- **Keep unread correlations with a flag and no consequence.** Rejected: the 1 % claim would rest on constants that nobody in the project has seen in print.
- **Require primary sources only.** Rejected: several are behind paywalls; a secondary source that prints the formula can be checked just as well, provided it is cited as secondary.

## Consequences

- The repository history must not contain the INAC file. PR #114 removes it from its branch history before merge (ADR 0031).
- Tests cannot depend on a file that is not in the repository. They use data generated in the repository and run the user file only when a path is given.
- Results that use a user-supplied file are reproducible through the recorded SHA-256 and the transcription instructions.
- The gate reports of M1 and M2 list every `not read` item on their path; the list must be empty for the gate to close.
- The user may override any part of this ruling (D13).
