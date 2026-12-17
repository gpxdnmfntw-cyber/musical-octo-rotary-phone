#!/usr/bin/env python3
"""Author self-check before a pull request is marked ready for review (PLAN.md D41, ADR 0041 §3).

Runs on the checked-out branch, offline, with git only. It looks for the items that reviews
flagged repeatedly (measured in ADR 0041: 59 blocking items on 27 reviewed pull requests) and
that a script can see. It does not replace the review: a clean run says the mechanical items
are done, nothing about correctness.

Usage: tools/ci/preflight.py [--base <ref>] [--body <file>] [--no-fetch]
  --base   integration ref (default origin/claude/serene-cray-nyaihk)
  --body   the pull-request description as a file; checks its declarations
Output: a Markdown table to paste into the pull request. Exit status 1 if a row is FAIL.
FAIL = must be fixed before review. NOTE = answer it in the pull-request description.
"""
import argparse
import pathlib
import re
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="origin/claude/serene-cray-nyaihk")
ap.add_argument("--body")
ap.add_argument("--no-fetch", action="store_true")
A = ap.parse_args()
ROOT = pathlib.Path(__file__).resolve().parents[2]


def git(*a, check=True):
    r = subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"git {' '.join(a)} failed: {r.stderr.strip()}")
    return r.stdout


rows = []


def row(rule, status, text):
    rows.append((rule, status, text))


def short(items, n=6):
    items = list(items)
    return ", ".join(f"`{i}`" for i in items[:n]) + (f" and {len(items) - n} more" if len(items) > n else "")


if not A.no_fetch and A.base.startswith("origin/"):
    subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin", A.base[len("origin/"):]], capture_output=True)
base = git("rev-parse", A.base).strip()
head = git("rev-parse", "HEAD").strip()
mb = git("merge-base", base, head).strip()
files = [f for f in git("diff", "--name-only", f"{mb}..{head}").splitlines() if f]
status = {l.split("\t")[-1]: l[0] for l in git("diff", "--name-status", f"{mb}..{head}").splitlines() if l}

# Added lines per file: {file: [(line_no, text)]}
added, removed = {}, {}
cur, ln = None, 0
for l in git("diff", "-U0", f"{mb}..{head}").splitlines():
    if l.startswith("+++ "):
        cur = l[6:] if l.startswith("+++ b/") else None
    elif l.startswith("--- "):
        old = l[6:] if l.startswith("--- a/") else None
    elif l.startswith("@@"):
        ln = int(re.search(r"\+(\d+)", l).group(1))
    elif l.startswith("+") and cur:
        added.setdefault(cur, []).append((ln, l[1:]))
        ln += 1
    elif l.startswith("-") and old:
        removed.setdefault(old, []).append(l[1:])

# 1. Base and conflicts ---------------------------------------------------------------
behind = int(git("rev-list", "--count", f"{head}..{base}").strip())
mt = subprocess.run(["git", "-C", str(ROOT), "merge-tree", "--write-tree", "--name-only", base, head],
                    capture_output=True, text=True)
if mt.returncode == 1:
    conf = [l for l in mt.stdout.splitlines()[1:] if l and not l.startswith(("Auto-merging", "CONFLICT"))]
    conf = conf[:conf.index("")] if "" in conf else conf
    row("merge", "FAIL", f"conflicts with the integration tip in {short(conf)}: merge `{A.base}` into the branch")
elif behind:
    row("merge", "PASS", f"{behind} commits behind the integration tip, merges cleanly")
else:
    row("merge", "PASS", "contains the integration tip")

# 2. Stack ----------------------------------------------------------------------------
others = []
for l in git("for-each-ref", "--format=%(refname:short) %(objectname)", "refs/remotes/origin").splitlines():
    name, sha = l.split()
    if sha in (head, base) or name in (A.base, "origin/HEAD") :
        continue
    if subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", sha, head]).returncode == 0 and \
       subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", sha, base]).returncode != 0:
        others.append(name[len("origin/"):])
body = pathlib.Path(A.body).read_text(encoding="utf-8") if A.body else None
if others:
    declared = body is not None and re.search(r"Depends on #\d+", body)
    row("stack", "PASS" if declared else ("FAIL" if body is not None else "NOTE"),
        f"contains unmerged branches {short(others)}: the description must say `Depends on #n` for each, "
        "and the pull request stays a draft until they are merged (ADR 0041 §5)")
else:
    row("stack", "PASS", "no unmerged branch of another pull request is contained")

# 3. Files with one writer (ADR 0044) -------------------------------------------------
if any(re.match(r"\| D\d+ \|", t) for _, t in added.get("PLAN.md", [])):
    row("D44", "FAIL", "adds a row to the PLAN.md §1 table: the table is closed at D40; a decision is its record file")
if "docs/decisions/README.md" in files and not any(f.endswith("gen_decision_index.py") for f in files):
    row("D44", "FAIL", "edits `docs/decisions/README.md`: it is generated on the integration branch after the merge")
if removed.get("README.md"):
    row("D44", "NOTE", f"changes {len(removed['README.md'])} existing lines of `README.md`: add lines only where possible "
        "(added lines merge by union; changed lines conflict with every other pull request that changes them). "
        "The Status section is updated by gate pull requests")
if not any(r[0] == "D44" for r in rows):
    row("D44", "PASS", "no edit to the PLAN.md §1 table, the decision index or existing README lines")

# 4. Source checks --------------------------------------------------------------------
for name, cmd in (("D15", ["tools/ci/check_chebyshev_only.py"]), ("readme-sync", ["tools/ci/check_readme_sync.py", "."]),
                  ("records", ["tools/ci/gen_decision_index.py", "--check", "--records-only"])):
    if not (ROOT / cmd[0]).is_file():
        continue
    r = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    row(name, "PASS" if r.returncode == 0 else "FAIL", f"`{cmd[0]}`" + ("" if r.returncode == 0 else ": " + "; ".join(out[:3])))

LIB = lambda f: f.startswith(("include/", "src/", "apps/", "app/")) and f.endswith((".hpp", ".cpp", ".h"))
TEST = lambda f: f.startswith("tests/") and f.endswith((".hpp", ".cpp"))
code = lambda t: re.sub(r"//.*$", "", t)

# 5. D16: constants that look chosen --------------------------------------------------
NUM = re.compile(r"(?<![\w.])(\d+\.?\d*[eE]-?\d+|0\.\d+)(?![\w.])")
WORD = re.compile(r"tol|eps|thresh|floor|cap\b|max_|min_|limit|safety|factor|relax|damp|cutoff", re.I)
hits = [f"{f}:{n}" for f in added if LIB(f) for n, t in added[f] if NUM.search(code(t)) and WORD.search(code(t))]
row("D16", "NOTE" if hits else "PASS",
    (f"{len(hits)} added library lines set a tolerance-like constant ({short(hits, 8)}): for each, the description states "
     "the derivation, or that it is a declared model input with its default") if hits else
    "no added tolerance-like constant in library code")
hits = [f"{f}:{n}" for f in added if TEST(f) for n, t in added[f]
        if re.search(r"\b(fnorm_?tol|scsteptol|step_tol\w*|newton_tol|max_iter\w*|eta\w*)\s*=", code(t))]
if hits:
    row("D16", "NOTE", f"tests override solver settings at {short(hits, 8)}: tests assert orders and round-off identities; "
        "an override needs the reason next to it (D16, D29)")

# 6. D19 / D34: status and admissibility ----------------------------------------------
hits = [f"{f}:{n}" for f in added if LIB(f) or TEST(f) for n, t in added[f]
        if re.search(r"\benum\s+(class\s+)?\w*[Ss]tatus\b", code(t))]
if hits:
    row("D19", "NOTE", f"new status enum at {short(hits)}: EOS status is `stdg::euler::eos_status` everywhere (D19, D34); "
        "say why this one is not an EOS status, or remove it")
hits = [f"{f}:{n}" for f in added if LIB(f) for n, t in added[f]
        if re.search(r"invalid", t) and re.search(r"\bp\w*\)?\s*(<=?|>)\s*0(\.0?)?\b", code(t))]
if hits:
    row("D19", "NOTE", f"{short(hits)} ties `invalid` to the sign of a pressure: check against the hard conditions of ADR 0019 "
        "(a non-positive pressure of a stiffened phase is not one of them)")
hits = [f"{f}:{n}" for f in added if LIB(f) for n, t in added[f]
        if re.search(r"alpha_min", t) and re.search(r"=\s*\d", code(t)) and not re.search(r"cbrt|6\.0\d*e-6|epsilon", t)]
if hits:
    row("D19", "NOTE", f"{short(hits)} sets `alpha_min`: it is a declared model input with default u^(1/3) (ADR 0019 §4)")
if not any(r[0] == "D19" for r in rows):
    row("D19", "PASS", "no new status enum, no `invalid` tied to a pressure sign, no literal `alpha_min`")

# 7. D17: scaling declared ------------------------------------------------------------
newhdr = [f for f in files if status.get(f) == "A" and f.startswith("include/stdg/") and f.endswith(".hpp")]
unscaled = [f for f in newhdr if re.search(r"\bresidual\s*\(", (ROOT / f).read_text(errors="replace"))
            and not re.search(r"scal|magnitude", (ROOT / f).read_text(errors="replace"), re.I)]
row("D17", "NOTE" if unscaled else "PASS",
    f"{short(unscaled)} define a residual and never mention scaling: declare the unknown and residual magnitudes (ADR 0017)"
    if unscaled else "every new header with a residual mentions its scaling")

# 8. D30: data with a stated source ---------------------------------------------------
DATA_EXT = (".csv", ".dat", ".kv", ".json", ".tsv", ".tab", ".endf", ".bin", ".h5", ".txt")
bad = []
for f in files:
    if status.get(f) != "A" or not (f.startswith("data/") or f.endswith(DATA_EXT)) or f.endswith(("CMakeLists.txt", "requirements.txt")):
        continue
    p = ROOT / f
    texts = [p.read_text(errors="replace")[:20000]] + [q.read_text(errors="replace") for q in
                                                        (p.parent / "README.md", p.parent / "SOURCES.md") if q.is_file()]
    t = "\n".join(texts)
    if not (re.search(r"source", t, re.I) and re.search(r"licen[cs]e|terms|public domain", t, re.I)):
        bad.append(f)
row("D30", "FAIL" if bad else "PASS",
    f"{short(bad)}: no source and licence/terms in the file or in a README.md next to it (ADR 0030, CONTRIBUTING.md)"
    if bad else "every added data file states its source and terms (in the file or the README.md next to it)")

# 9. Tests ----------------------------------------------------------------------------
newmods = sorted({f.split("/")[2] for f in files if status.get(f) == "A" and f.startswith("include/stdg/") and f.count("/") >= 3
                  and not (ROOT / "tests" / f.split("/")[2]).is_dir()})
unreg = []
for f in files:
    if status.get(f) == "A" and re.match(r"tests/[^/]+/test_\w+\.(cpp|py)$", f):
        cm = ROOT / pathlib.Path(f).parent / "CMakeLists.txt"
        stem = pathlib.Path(f).stem
        mod = pathlib.Path(f).parent.name
        keys = {pathlib.Path(f).name, stem, stem.removeprefix("test_"), stem.removeprefix(f"test_{mod}_")}
        if not cm.is_file() or not any(k in cm.read_text() for k in keys):
            unreg.append(f)
if newmods or unreg:
    row("tests", "FAIL", (f"modules without `tests/<module>/`: {short(newmods)}. " if newmods else "") +
        (f"test sources not registered in CMake: {short(unreg)}" if unreg else ""))
else:
    row("tests", "PASS", "every new module has a test directory and every new test source is registered")

# 10. Size ----------------------------------------------------------------------------
n_add = sum(len(v) for f, v in added.items() if not f.startswith(("data/", "docs/")))
row("size", "NOTE" if n_add > 2000 else "PASS",
    f"{n_add} added lines outside `docs/` and `data/` in {len(files)} files" +
    (": state in the description why it is not split (ADR 0041 §5)" if n_add > 2000 else ""))

# 11. Description ---------------------------------------------------------------------
if body is not None:
    miss = [s for s in ("Risk class:", "Decisions requested", "Generated by [Claude Code]") if s not in body]
    row("body", "FAIL" if miss else "PASS", f"description lacks {short(miss)}" if miss else "risk class, decisions requested and footer are present")

print(f"### Preflight (`tools/ci/preflight.py`)\n\n- Head `{head}`, integration tip `{base}`\n")
print("| Rule | Result | Finding |\n|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]} |")
fail = sum(r[1] == "FAIL" for r in rows)
print(f"\n**{'FAIL' if fail else 'PASS'}**: {fail} to fix, {sum(r[1] == 'NOTE' for r in rows)} to answer in the description.")
sys.exit(1 if fail else 0)
