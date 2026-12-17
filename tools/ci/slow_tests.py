#!/usr/bin/env python3
"""Decide which tests labelled `slow` a verification leg may skip (PLAN.md D42, ADR 0042 §3).

A slow test is skipped only if nothing it is built from or reads has changed since a commit
on which it passed. The inputs are not declared by hand: they are the compiler's own
dependency records (`ninja -t deps`) for every object linked into the test executable, plus
the conservative set below. The tests are serial and deterministic, so the same inputs give
the same result.

A slow test is RUN if, between <base> and HEAD, any of these changed:
  - a source or header among the dependencies of its executable,
  - a file in its own tests/<dir>/,
  - anything under data/, cmake/, tools/, or a CMakeLists.txt,
or if its inputs cannot be established (not a Ninja-built executable, no dependency record).

Usage: slow_tests.py <build_dir> <base_commit> [repo_root]
Prints one line per slow test: "SKIP <name>" or "RUN <name> <reason>".
<base> is the integration tip the train was built on: the previous verified commit (ADR 0042 §4).
"""
import json
import pathlib
import subprocess
import sys

bdir = pathlib.Path(sys.argv[1]).resolve()
base = sys.argv[2]
root = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else ".").resolve()


def run(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


tests = json.loads(run("ctest", "--test-dir", str(bdir), "--show-only=json-v1") or '{"tests": []}')["tests"]
slow = []
for t in tests:
    labels = next((p["value"] for p in t.get("properties", []) if p["name"] == "LABELS"), [])
    if "slow" in labels:
        slow.append(t)
if not slow:
    sys.exit(0)

diff = run("git", "-C", str(root), "diff", "--name-only", base, "HEAD")
if diff is None:
    for t in slow:
        print(f"RUN {t['name']} base commit {base} not found")
    sys.exit(0)
changed = {f for f in diff.splitlines() if f}
glob = sorted(f for f in changed if f.startswith(("data/", "cmake/", "tools/")) or f.endswith("CMakeLists.txt"))

# Dependency records: "<object>: #deps N, ..." followed by indented paths.
deps, cur = {}, None
for line in (run("ninja", "-C", str(bdir), "-t", "deps") or "").splitlines():
    if line and not line.startswith(" "):
        cur = line.split(":")[0]
        deps[cur] = set()
    elif line.strip() and cur:
        deps[cur].add(line.strip())


def rel(p):
    p = pathlib.Path(p)
    p = p if p.is_absolute() else (bdir / p)
    try:
        return str(p.resolve().relative_to(root))
    except ValueError:
        return None


for t in slow:
    name, cmd = t["name"], t.get("command") or [""]
    if glob:
        print(f"RUN {name} changed: {glob[0]}" + (f" (+{len(glob) - 1})" if len(glob) > 1 else ""))
        continue
    exe = pathlib.Path(cmd[0])
    try:
        target = str(exe.resolve().relative_to(bdir))
    except ValueError:
        print(f"RUN {name} not an executable of this build")
        continue
    inputs = run("ninja", "-C", str(bdir), "-t", "inputs", target)
    if inputs is None:
        print(f"RUN {name} no ninja target")
        continue
    srcs, objs = set(), 0
    for i in inputs.split():
        if i in deps:
            objs += 1
            srcs |= deps[i]
        srcs.add(i)
    if not objs:
        print(f"RUN {name} no dependency record")
        continue
    mine = {r for r in map(rel, srcs) if r}
    hit = sorted(f for f in changed if f in mine)
    # the source directory of the test: where its CMakeLists.txt registered it
    own = sorted({str(pathlib.Path(m).parent) for m in mine if m.startswith("tests/") and pathlib.Path(m).name.startswith("test_")})
    hit += sorted(f for f in changed if any(f.startswith(d + "/") for d in own) and f not in hit)
    if hit:
        print(f"RUN {name} changed: {hit[0]}" + (f" (+{len(hit) - 1})" if len(hit) > 1 else ""))
    else:
        print(f"SKIP {name}")
