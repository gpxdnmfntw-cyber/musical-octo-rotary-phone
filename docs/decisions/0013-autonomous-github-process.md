# 0013. Process: autonomous team on GitHub

Status: Accepted

Source: PLAN.md D13

## Context

The project is developed by an autonomous team of agents. The user follows progress and may intervene on GitHub (PLAN.md D13, CONTRIBUTING.md).

## Decision

- Subagents work in separate git worktrees, one branch, one issue and one pull request per work package.
- The lead reviews, tests and merges into `claude/serene-cray-nyaihk`. Work package agents never merge.
- An independent review agent reviews each layer.
- The lead approves each layer gate through a gate issue.
- All notes, design discussion and decisions are recorded on GitHub (issues, pull request descriptions and reviews, `docs/`). Anything the user writes on GitHub takes precedence over agent decisions.
- Every issue, pull request, review and comment posted by an agent ends with a Claude Code footer.

## Alternatives considered

Not recorded in PLAN.md.

## Consequences

- Gate criteria are recorded in `docs/gates/Lx.md`, with a gate issue summarising the evidence (CONTRIBUTING.md item 7).
- Design reasoning and rejected alternatives belong in issues, pull requests or `docs/`, not only in commit messages (CONTRIBUTING.md item 8).
- Dependent layers start only after the gate issue of the previous layer is closed.
