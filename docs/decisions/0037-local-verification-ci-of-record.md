# 0037. Process: GitHub Actions is not used; local verification is the CI of record

Status: Accepted. User decision (D13, D20), recorded by the decision authority.

## Context

The user ruled: "I am poor, no GH Action." GitHub Actions cannot start jobs on this account; every check run on GitHub ends with a billing annotation, whatever the commit contains. Since 2026-12-16 the open pull requests carry a comment with a local run of the same steps instead (for example PRs #111, #115, #119).

CONTRIBUTING.md step 5 and ADR 0013 say that a pull request is mergeable only with green CI. That rule needs a new meaning. This record gives it one. It does not change what is checked or what passes.

Evidence used:

- `.github/workflows/ci.yml` on the integration branch: three jobs (Chebyshev-only conformance, README sync, build and `ctest` with `g++-13` and `clang++-18`, `RelWithDebInfo`, `-DSTDG_WERROR=ON`). It has no sanitizer job and no separate Python job.
- PR #127 (merged: `tools/ci/local_ci.sh`, the CONTRIBUTING.md section "Local CI (CI of record)", the pull-request template): the script reproduces these three jobs and prints a summary with the commit and the tool versions. It has no sanitizer leg and does not list expected failures.
- The review of PR #115 ran a separate ASan and UBSan build by hand. No pull request so far was merged on a sanitizer run that is part of a rule.

## Decision

### 1. No GitHub Actions

- GitHub Actions is not used. No work depends on a check run on GitHub, and a failed check run on GitHub says nothing about a commit.
- **Local verification is the CI of record.** "Green CI" in CONTRIBUTING.md, ADR 0013 and every gate definition means: the verification of §2 passed on the commit of §3, and the evidence of §4 is posted on the pull request.
- The entry point is `tools/ci/local_ci.sh`.

### 2. What local verification covers

| Leg | Content | Required for |
|---|---|---|
| Chebyshev-only | `python3 tools/ci/check_chebyshev_only.py` | every pull request |
| README sync | `python3 tools/ci/check_readme_sync.py .` | every pull request |
| GCC | `g++-13`, `-DSTDG_WERROR=ON`, `RelWithDebInfo`, full build, full `ctest` | every pull request that changes C++, CMake, a test, bundled data, or a Python file that a test runs |
| Clang | `clang++-18`, same configuration, full build, full `ctest` | the same |
| Sanitizer | one of the two compilers, `Debug`, `-fsanitize=address,undefined -fno-sanitize-recover=all`, full `ctest` | every pull request that changes C++ |
| Python | the Python tests registered with CTest run inside the GCC and Clang legs with the interpreter of `tools/verification/requirements.txt`; in addition, a pull request that changes a Python tool, a theory check script or a decision evidence script runs that script (and its self-test, where one exists) | as stated |

- `ctest` runs all tests. A leg passes only if every test passes. Expected-failure markers are governed by ADR 0040 §2.
- A documentation-only pull request (Markdown only) runs the two checks; the other legs are listed as not run.
- A pull request that changes a script without a test (for example `local_ci.sh` itself) shows a run of that script.
- The `ctest` timeout, the number of build jobs and `OMP_NUM_THREADS` are path parameters in the sense of D24: they are stated in the evidence and cannot change what passes. A test that hits the timeout fails. Under the sanitizer leg a longer timeout may be used and is stated.
- Legs may be added by the lead. A leg is removed, or a required leg made optional, only by a recorded decision.

### 3. Which commit is verified

- **The verified commit is the exact merge result:** the tree that the integration branch will have after the merge.
- This is the head of the pull request if the current tip of the integration branch is an ancestor of it (`git merge-base --is-ancestor`), and otherwise a local merge of the head with that tip.
- The evidence is valid for a merge only while that holds. If the integration branch moves before the merge, the evidence is stale and the run is repeated on the new merge result. Merges are therefore done one at a time.
- The working tree is clean. A run on a dirty tree is not evidence.

### 4. Evidence posted on each pull request

One comment on the pull request, before the merge, with:

1. the verified commit, the head of the pull request and the tip of the integration branch it contains (full hashes);
2. host and tool versions: operating system, compilers, CMake, Python;
3. one row per leg of §2: result, and for build legs the `ctest` count (passed of total);
4. the names of all tests that are expected failures, skipped or disabled, and of every leg that was not run, with the reason;
5. the options used (jobs, timeout, `OMP_NUM_THREADS`);
6. who ran it (author, reviewer or lead).

The summary that `local_ci.sh` prints is this comment; it is posted unedited. A statement that the checks passed, without these items, is not evidence.

### 5. Workflow files

`.github/workflows/ci.yml` stays in the repository as the documentation of the job set. `local_ci.sh` and the workflow file describe the same legs; a pull request that changes one changes the other. Legs of §2 that the workflow file does not have yet (sanitizer) are added to both. Turning GitHub Actions on again is the user's decision.

## Alternatives considered

- **Pay for GitHub Actions.** Rejected by the user.
- **A self-hosted runner.** Not adopted: it needs a machine that is always on, which the project does not have, and it is still GitHub Actions.
- **Another hosted CI service.** Not evaluated. The decision is about cost, and local runs already exist on every open pull request.
- **Merge on the author's statement that the tests pass.** Rejected: the commit, the tool versions and the list of tests that did not run are what make a run checkable by a reviewer.
- **Verify the head of the pull request only.** Rejected: with about twenty open pull requests against one integration branch, a head that passes can fail after the merge. Recent merges needed conflict resolution in README.md, PLAN.md and the decision index (the D19 and D20–D22 records, PR #111).
- **Delete the workflow files.** Rejected: they are the shortest exact statement of the job set, and they make a later return to hosted CI a one-line change.

## Consequences

**Gates under D16 and D24.**

- Nothing changes in what a test or a gate accepts. D16 (no tuned thresholds), D24 (what converged means, two-sided order verdicts) and D29 (solve levels) are unchanged.
- Gate evidence (`docs/gates/`, `docs/verification/`, the M1 and M2 reports) is produced by local runs. A gate report states the commit, the host and the tool versions of the run that produced its numbers, as §4 does.
- A gate is evaluated with both compilers. Because no acceptance threshold is tuned (D16), results differ between compilers only at round-off level; a two-sided order verdict, a round-off identity or a certificate status (D24 §6) that differs between the two compilers is a finding and is reported, not averaged away.
- Solver statistics stay reported and are not asserted (D24 §2). They are in the test output and in the gate report; the evidence comment of §4 does not need them.

**Reviews.**

- The reviewer checks that the evidence of §4 exists for the commit under review and names the legs that were not run.
- A review that verifies a claim runs it: the reviewer builds the head and runs at least the tests of the changed modules, and for C++ changes the sanitizer leg on them, and says what was run. A review that ran nothing says so.
- The lead merges only with the evidence of §3 and §4. Work-package agents do not merge (unchanged).
- A red check mark on GitHub is ignored.

**Documents.**

- CONTRIBUTING.md step 5 and its section "Local CI (CI of record)", the pull-request template and `tools/ci/local_ci.sh` came with PR #127. The lead brings the script and the workflow file in line with §2 to §4: the sanitizer leg, both hashes of §4 item 1, and the list of expected failures, skipped and disabled tests in the summary. Until the script has the sanitizer leg, that leg is run by hand and reported in the same comment. CONTRIBUTING.md points to this record.
- ADR 0013 stays in force; its "CI" is read with this record.
