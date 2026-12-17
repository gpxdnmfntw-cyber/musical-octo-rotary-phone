#!/usr/bin/env python3
"""Analysis of the JSON reports written by the EOS surrogate verification suite.

The C++ suite (tests/eos_surrogate) writes one JSON report per surrogate when STDG_EOS_VERIFY_OUT
names a directory.  This script
  * re-derives pass/fail of every check from its own numbers (measured <= limit, nothing else), so a
    report cannot claim a pass the numbers do not support,
  * groups the checks by area (accuracy, consistency, stability, smoothness, status, release, ...),
  * prints the measured/claimed ratios against the header claims of the surrogate, and
  * writes a markdown summary (--md) to stdout or a file.

Usage:  analyze.py REPORT.json [REPORT.json ...] [--md OUT.md] [--strict]
Exit status is 1 when any check fails (or a report disagrees with its own numbers) with --strict.
"""
import argparse
import json
import math
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def recheck(check):
    """Pass iff measured <= limit; a NaN measurement never passes.  Yes/no checks carry flag=true."""
    if check.get("flag"):
        return bool(check["pass"])
    m, lim = check["measured"], check["limit"]
    if m is None or lim is None:
        return False
    if isinstance(m, float) and math.isnan(m):
        return False
    return m <= lim


def summarize(rep, name):
    lines = []
    claims = rep.get("claimed", {})
    lines.append(f"## {rep.get('surrogate', name)}\n")
    lines.append(f"Header claims: {claims.get('source', '(none)')}\n")
    bad = []
    disagree = []
    groups = {}
    for c in rep["checks"]:
        ok = recheck(c)
        if ok != bool(c["pass"]):
            disagree.append(c["id"])
        if not ok:
            bad.append(c)
        groups.setdefault(c["group"], []).append(c)
    n = len(rep["checks"])
    lines.append(f"{n - len(bad)} of {n} checks pass.\n")
    if disagree:
        lines.append("REPORT INCONSISTENT with its own numbers: " + ", ".join(disagree) + "\n")
    for g, cs in groups.items():
        lines.append(f"### {g}\n")
        lines.append("| check | measured | limit | measured/limit | pass | note |")
        lines.append("|---|---|---|---|---|---|")
        for c in cs:
            lim = c["limit"]
            ratio = (c["measured"] / lim) if lim not in (0, 0.0) else (0.0 if c["measured"] == 0 else float("inf"))
            note = c["note"].replace("|", "/")[:110]
            lines.append(f"| {c['id']} | {c['measured']:.4g} | {lim:.4g} | {ratio:.3g} | {'yes' if recheck(c) else 'NO'} | {note} |")
        lines.append("")
    for t in rep.get("tables", []):
        if not t["rows"]:
            continue
        lines.append(f"### table {t['name']} ({len(t['rows'])} rows)\n")
        lines.append("| " + " | ".join(t["columns"]) + " |")
        lines.append("|" + "---|" * len(t["columns"]))
        for r in t["rows"][:40]:
            lines.append("| " + " | ".join(f"{x:.5g}" for x in r) + " |")
        if len(t["rows"]) > 40:
            lines.append(f"| ... {len(t['rows']) - 40} more rows |")
        lines.append("")
    if rep.get("notes"):
        lines.append("### notes\n")
        for k, v in rep["notes"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    return "\n".join(lines), bad, disagree


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--md", help="write markdown here instead of stdout")
    ap.add_argument("--strict", action="store_true", help="exit 1 on any failing or inconsistent check")
    a = ap.parse_args()
    out, nfail = [], 0
    for p in a.reports:
        text, bad, dis = summarize(load(p), p)
        out.append(text)
        nfail += len(bad) + len(dis)
        for c in bad:
            print(f"FAIL {p}: {c['id']} measured {c['measured']:.4g} limit {c['limit']:.4g}", file=sys.stderr)
    md = "\n".join(out)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(md)
    else:
        print(md)
    return 1 if (a.strict and nfail) else 0


if __name__ == "__main__":
    sys.exit(main())
