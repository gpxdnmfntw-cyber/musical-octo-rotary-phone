# 0042. Process: GitHub Actions is the CI of record again; a pull request is merged as soon as it is approved, green and mergeable

Status: Accepted (user decision)

Source: user decisions of 2026-12-17 (repository made public; "we don't need to run the ctest in our cloud environment; GH pull requests say task done, checks done then good to go"); supersedes ADR 0037 §1 to §4

Summary: **The only merge evidence is the hosted run on the head of the pull request; the steward merges at once.** User decision; supersedes the local-CI requirement of D37. `.github/workflows/ci.yml` runs, in parallel, the source checks, GCC 13 and Clang 18 (`-DSTDG_WERROR=ON`, `ctest` with the Python tests), an ASan+UBSan leg, and the tests labelled `slow` with both compilers; the job `CI ok` sums them up. Merge rule: label `state:ready-to-merge`, `CI ok` green on the current head, no conflict: merged immediately, by the merge steward, with `tools/ci/merge_ready.sh`. No session builds or runs `ctest` as merge evidence. A red run of the integration branch is fixed or reverted before anything else is merged. ADR 0042.

## Context

- D37 (ADR 0037) made local runs the CI of record because GitHub Actions could not start jobs. The user has since made the repository public; hosted runs are free and work.
- Measured. Local, `tools/ci/local_ci.sh` on the integration tip `dbcfd7c` (58 tests), in the shared container (4 CPUs, `-j2`, load average 7 to 13 from other agents' builds): GCC leg 370 s, Clang leg 666 s, 1037 s in all, and no sanitizer leg; test time 54 s and 100 s of that (slowest: `verify_mms_symbolic`, 27 s). `test_eos_surrogate_if97` of #122 takes 346 s per compiler. Hosted, the same commit (run 49947384573): GCC job 3 min 22 s, Clang job 2 min 58 s, side by side, 3.5 min in all. Earlier hosted runs took 5 to 6 min, 8 to 10 min for #122.
- Under ADR 0037 §3 every merge made the evidence of every other pull request stale, so merges were serial at one local run each: at most 3 per hour in the shared container.
- A merge queue is not available: the repository belongs to a user account, and a pull request is queued through GraphQL or the web page only. The agents use REST.

## Decision

1. **CI of record.** The hosted workflow `.github/workflows/ci.yml` is the CI of record. The evidence for a merge is the check `CI ok` on the current head commit of the pull request. A run on a pull request tests the merge of the head with the integration tip at the time of the run. It is not repeated because the integration branch moved.
2. **Jobs**, each a call of `tools/ci/local_ci.sh`, which stays the single definition of the legs:

   | Job | Content |
   |---|---|
   | `checks` | Chebyshev-only (D15), README sync, decision record headers |
   | `gcc`, `clang` | `g++-13` / `clang++-18`, `RelWithDebInfo`, `-DSTDG_WERROR=ON`, full build, `ctest` (C++ and Python tests) without the tests labelled `slow` |
   | `san` | `g++-13`, `Debug`, `-fsanitize=address,undefined -fno-sanitize-recover=all`, `ctest` without the tests labelled `slow` |
   | `gcc (slow tests)`, `clang (slow tests)` | the tests labelled `slow` |
   | `CI ok` | succeeds only if all of the above succeeded |

   - A test that takes more than 60 s with either compiler is labelled `slow` (`stdg_add_test(... LABELS slow)`). It is still run on every pull request, on its own runners. It is not run under the sanitizers; the code it exercises must also be reached by a test that is.
   - Every test carries the name of its `tests/<dir>` as a `ctest` label.
   - ccache is used where installed (hosted: restored per leg). A hit is the object of an identical preprocessed source, compiler and flags; it cannot change what passes.
   - A new push to a pull request cancels the run of the previous push.
   - Expected-failure and disabled tests are named in the job summary (ADR 0040 §2 unchanged). Nothing changes in what a test or a gate accepts (D16, D24, D29).
3. **Merge rule.** A pull request is merged immediately when: it is not a draft; it has the label `state:ready-to-merge` (ADR 0041 §4) and not `state:needs-ruling`; `CI ok` succeeded on its current head; GitHub reports no conflict. The merge steward runs `tools/ci/merge_ready.sh` in a loop; it merges with the head commit pinned, so a push after the check cannot slip in. There is no batch and no waiting for the lead. A pull request with a conflict gets `state:needs-rebase`; its owner merges the integration branch into it (no rebase, no force push) and the new head is checked again.
4. **Red integration branch.** The workflow also runs on every push to the integration branch. If that run fails, the steward names the merge that broke it; the owner fixes it in a pull request labelled `state:fixes-integration`, or the steward reverts the merge, whichever is green first. Until then `merge_ready.sh` merges nothing else. This replaces the "exact merge result" of ADR 0037 §3: a combination of two green pull requests that fails is found one run later (about 4 to 10 min) instead of being excluded beforehand.
5. **Local runs.** No session builds or runs `ctest` to produce merge evidence, and no summary comment is posted. An author or reviewer may run `tools/ci/local_ci.sh --tier fast` (GCC, without slow tests) or any leg while developing or to verify a claim. During an outage of GitHub Actions, ADR 0037 applies again with `local_ci.sh --tier full`.
6. **Branch protection** (a required `CI ok` on the integration branch) is not needed for this rule and is not set up here; it is the user's setting to make.

## Alternatives considered

- **Keep ADR 0037 (local runs on the exact merge result).** Superseded by the user. It cost 17 min of a shared machine per merge and made merges serial.
- **A merge train**: one commit with all ready pull requests, verified once by a hosted run, then a fast-forward of the integration branch. It keeps the exact-merge-result property at one run per batch. Not adopted: the user chose the simpler rule; it can be added later without changing the jobs.
- **Skip slow tests unless their inputs changed.** Not needed: they run on their own free runners in parallel.

## Consequences

- ADR 0037 §1 to §4 are superseded; its §5 is reversed (`local_ci.sh` defines the legs, the workflow calls it). PR #137 (a sanitizer leg and D37 evidence for the old `local_ci.sh`) is superseded by this record's script; it should be closed, or reduced to what this script lacks.
- Expected: feedback on a push in 4 to 10 min without using the container; merges limited by review, not by verification.
- The `san` leg is new as a rule; if it finds defects in merged code, they are fixed first under §4.
