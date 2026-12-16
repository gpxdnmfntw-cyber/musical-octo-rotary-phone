# Contribution workflow

This project is developed by a lead agent coordinating work-package (WP) subagents,
with the user approving each roadmap layer. See `PLAN.md` for design decisions.

## GitHub workflow

1. **Issues.** Every WP has a GitHub issue (label `layer:Lx`, `wp`) with scope, owned
   files, interface contract and acceptance criteria. Discussion of scope happens there.
2. **Branches.** One branch per WP: `claude/<layer>-<wp-slug>` (e.g. `claude/l0-cheb`),
   created from the latest `claude/serene-cray-nyaihk` (the default/integration branch).
3. **Commits.** Small, logically scoped commits with descriptive messages.
4. **Pull requests.** Open a PR into `claude/serene-cray-nyaihk` using the PR template;
   reference the issue with `Closes #n`. Open it as a draft while work is in progress,
   mark ready for review when acceptance criteria are met.
5. **CI.** GitHub Actions builds and tests with GCC 13 and Clang 18 (`-Werror`).
   A PR is mergeable only with green CI. Never disable or weaken a test to get green.
6. **Review and merge.** The lead reviews (plus an independent review agent per layer),
   requests changes via PR review comments, and merges. WP agents never merge.
7. **Layer gates.** When all WPs of a layer are merged, the lead opens a gate issue with
   `docs/gates/Lx.md`; the user approves it before dependent layers start.

## Code rules

- C++23, standard library only (SUNDIALS is the single approved dependency).
- Modify only files your WP owns; request interface changes in the issue.
- Tests use `tests/test_util.hpp` and are registered with `stdg_add_test`.
- Every numerical method needs a verification test (exactness or measured convergence order).
- Never fabricate citations; cite primary literature in comments where a formula comes from.
