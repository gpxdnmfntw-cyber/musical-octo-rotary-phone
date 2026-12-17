# 0072. Gate M1: two strict expected-failure markers for the missing model components, tied to the component inventory

Status: Accepted

Source: issue #89 (design-brief item B10 of PR #153), ADR 0040 §2, ADR 0031 §1, ADR 0068

Summary: **`test_apr1400_m1_gate` and `test_apr1400_m1_checker` may be registered `WILL_FAIL` under ADR 0040 §2, named here, while the driver's component inventory is incomplete, and only for that reason.** The tests fail while a component of ADR 0068 is missing and return success as soon as the inventory is complete, whatever the solve does; the strict marker then fails the run and has to be removed, after which the tests assert the certificate and the checker's verdict. A marker therefore never hides a solve that does not converge. Without the user's pump table the two tests are skipped, as `test_pump_inac` is. ADR 0072.

## Context

- ADR 0040 §2 allows an expected-failure marker only if: (1) it records a missing input that a named open work package supplies, never a numerical result; (2) it is strict; (3) the test asserts the final condition; (4) an ordinary test shows that the gate fails without the input; (5) a recorded decision names the marker and the marker names the decision and the issue; (6) the evidence lists it by name. A gate does not close while such a marker is on its path.
- PR #153 registers the two slow tests `WILL_FAIL` and asks for the decision of condition 5. The driver computes its component inventory from the build (`has_source`, the concept check on the port thermodynamics, the node kinds).
- A plain `WILL_FAIL` on "the state is certified" would also cover the case that all components exist and the steady solve fails. That is a numerical result, which condition 1 excludes.
- ADR 0031 §1: tests that need the pump table run when a path is given and are reported as skipped otherwise. Hosted CI has no table.

## Decision

1. The two markers are accepted under ADR 0040 §2, for the missing inputs P1 to P3 of ADR 0068, the pressurizer boundary and the wall heat term of PR #153 (ADRs 0069, 0070), the EOS of the gate (P6) and, for the checker test, `acceptance.py` in the tree (PR #111).
2. **Tied to the inventory.** CMake registers each test with `WILL_FAIL` together with a command-line flag. With the flag, the test returns failure if and only if the component inventory is incomplete, and prints the missing components; if the inventory is complete it returns success without judging the solve. Without the flag it asserts the final condition: the D24 certificate, and for the second test the exit status 0 of the checker for gate M1.
3. Removing the marker removes the flag in the same line. No other change to the test is needed (condition 3).
4. The ordinary test of condition 4 exists: `test_apr1400_m1` asserts the D48 file of the incomplete model (`not_certified`, no solve).
5. The marker text names this record, issue #89 and the pieces of ADR 0068 it waits for. PR descriptions list both tests by name while the markers exist (condition 6).
6. **No pump table.** When no table path is configured, both tests are skipped with the reason printed. A skip is not an expected failure and is listed as a skip.
7. M1 does not close while either marker exists.

## Alternatives considered

- **Plain `WILL_FAIL`.** Rejected: it hides a failed solve once the model is complete.
- **Keep the tests out of CTest until the components land** (the brief's alternative). Rejected: the gap would be recorded in prose only (ADR 0040, alternatives).
- **A test that passes while components are missing and asserts the certificate afterwards, with no marker.** Rejected: a passing gate test for an unassembled model reads as a passed gate in every summary.

## Consequences

- PR #153: the flag, the marker text, the skip without a table.
- These are the second and third expected-failure markers of the repository, both on the path of M1; the one of ADR 0040 is on the path of M2.
