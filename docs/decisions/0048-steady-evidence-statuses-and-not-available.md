# 0048. Steady-state evidence file: closed certificate statuses, and `null` for a value that is not available

Status: Accepted

Source: issue #146 item N1, PRs #111 and #145

Summary: **Every outcome of the steady-state driver is a well-formed evidence file; a format error means a defective writer, never a failed run.** The certificate status of D28 §5 stays closed at `certified`, `not_certified`, `stalled`; the writer writes no other value, and a run that ended `failed` or `unsolvable` writes the certificate of the state it describes, `not_certified` if none was obtained. `null` in place of a number computed by the run means "not available"; the checker counts an unavailable value it needs as a failure of that item (exit status of a failed gate), not as a format error. ADR 0048.

## Context

- D28 §5: the driver writes `steady_state.certificate` with the status of D24 §6 (`certified`, `not_certified`, `stalled`), the number of repeated solves and max|F_i|/(γ_n T_i); the checker judges. The checker of PR #111 (`acceptance.py` at `31cdc2c`) accepts exactly these three statuses and requires a number for every numeric member; anything else raises `FormatError`, exit status 2. A failed gate is exit status 1.
- PR #145 at `1cd1d7f`: `Certificate::status` has the type `Status`, which also has `unsolvable` and `failed`, and `to_json` writes its name. A non-finite number is written as `null`.
- So a run that failed can produce a file that the checker rejects as malformed. The two exits mean different things to a gate script: 2 is "the file cannot be judged", 1 is "the state does not meet §4".
- D24 §1: when the evaluation at a returned iterate fails, the norms "are reported as not available".

## Decision

1. **The status set of D28 §5 is closed.** It is the answer to one question, whether the described state is certified. `failed` (the continuation did not converge) and `unsolvable` (Σ rank deficient) are outcomes of the run; they belong to the driver's report and its log.
2. **The writer** writes the certificate of the state the file describes. If the run obtained none, the status is `not_certified`. The status in the file has a type that holds the three values only, or is mapped to them; either way a test passes a file of every driver outcome through the checker and none is a format error.
3. **`null` means not available** wherever the format has a number computed by the run: quantities, calibrated values, `max_scaled_residual`, the figures of the null transient and the drifts. The checker accepts it, prints `n/a`, and counts the item that needs the value as failed: a class P, C or G quantity, a calibrated parameter (inadmissible, as non-finite values already are), a drift, the duration. `max_scaled_residual` decides nothing by itself; the status does. A file with status `certified` is expected to have it finite, and the checker reports a `null` there as a failure of item 1 of §4.4.
4. **Still format errors:** unknown members, unknown IDs or statuses, wrong types, booleans as evidence (D28 §5), and the non-JSON tokens `NaN` and `Infinity`.
5. No tolerance and no new member is added to the format.

## Alternatives considered

- **Add `failed` and `unsolvable` to the status set.** Rejected: D28 §5 would then mix the state of the certificate with the history of the run, and the verdict does not need them.
- **A separate member for the run outcome.** Not adopted now: the checker would not use it. It can be added with the first consumer.
- **Keep `null` a format error and forbid the writer to write a file for a failed run.** Rejected: a gate script then cannot tell a failed run from a missing or broken file.

## Consequences

- PR #111 (or a follow-up if it is merged first): accept `null` as in Decision 3; `acceptance.md` states the two exit statuses by this rule.
- WP-SS (issue #146 N1): Decision 2 and its test.
- ADR 0028 §5 is read with this record.
