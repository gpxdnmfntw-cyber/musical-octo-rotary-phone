# Theory manual

Mathematical reference for the solver; see `PLAN.md` §3b. Chapters are Markdown with
GitHub math (`$...$`, `$$...$$`). Symbolic/numerical checks live in `checks/` and are run with
`python3 -m venv .venv && .venv/bin/pip install sympy numpy mpmath && .venv/bin/python checks/<script>.py`.

Conventions: results are labelled **Definition**, **Proposition** (proved here), **Proposition (cited)**,
**Conjecture**, or **Remark**; every non-original result carries a verified reference.

Design notes of work packages that carry proofs are kept here as well: `L1D-robustness.md` (troubled-cell
detection and subcell fallback for implicit slabs, checks `checks/l1d_*.py`).
