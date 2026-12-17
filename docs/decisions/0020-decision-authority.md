# 0020. Governance: design decisions delegated to the decision authority

Status: Accepted

Source: PLAN.md D20

## Context

Until now the lead agent both coordinated the work and took the design decisions, and put the larger ones to the user (for example D17, issue #76). The user ruled that this changes: design questions are decided and recorded by a separate decision authority (Fable), and the project works autonomously towards the DCD steady state (ADR 0021). ADR 0013 describes the process on GitHub and stays in force.

## Decision

- Design decisions are delegated to the decision authority (Fable).
- The decision authority decides on evidence: theory chapters and their check scripts, benchmark and verification results, and primary sources that were actually read. A source that was not read is marked as such.
- Every decision is recorded as a D-row in PLAN.md §1 and as an ADR in `docs/decisions/`, with the alternatives considered and the evidence.
- The lead coordinates, reviews, merges and implements through work-package agents. The lead and the work-package agents do not take design decisions. A design question that arises during implementation is raised in an issue and answered by a recorded decision.
- The user may override any decision at any time. An override is recorded as a D-row and an ADR like any other decision.

## Alternatives considered

- The lead decides and asks the user for confirmation on each major question (the practice up to D17). Rejected by the user's ruling: it makes progress wait for the user.
- Each work-package agent decides within its package. Rejected: decisions such as scaling, the acceptance metric or the junction model cross package boundaries and must be made once.

## Consequences

- PLAN.md is maintained by the lead, but the content of §1 changes only through a decision of the decision authority or an override by the user.
- A pull request that needs a design choice not covered by PLAN.md is blocked until the decision is recorded; reviewers check this.
- Earlier decisions stand as recorded. They can be revised by the same procedure.
