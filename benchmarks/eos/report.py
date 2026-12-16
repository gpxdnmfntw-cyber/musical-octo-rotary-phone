#!/usr/bin/env python3
"""Report for the L2-BM EOS benchmark (protocol: docs/eos/benchmark-protocol.md, section 7).

Usage (run with -I, input is benchmark output, not code):
    python3 -I benchmarks/eos/report.py results.jsonl > report.md

Reads the JSON lines written by bench_eos, forms the accuracy errors of protocol section 3.2,
and prints a markdown report. The decision rule of section 7 is applied only to candidates
that are not stand-ins; stand-ins (stiffened_gas, if97_reference) are reported, never ranked.
"""

import json
import math
import statistics
import sys
from collections import defaultdict

STANDINS = {"stiffened_gas", "if97_reference"}
TAU_TIGHT = 1e-6
TAU_LOOSE = 1e-4
ROBUST_GATE = 0.99
ITER_TIE = 0.10
RCOND_FACTOR = 2.0


def load(path):
    recs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def pctl(vals, q):
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return s[k]


def accuracy_errors(recs):
    """Per candidate: errors per quantity, pooled over all state sets (protocol 3.2)."""
    out = defaultdict(lambda: defaultdict(list))
    by_cand = defaultdict(list)
    for r in recs:
        if r.get("kind") == "accuracy":
            by_cand[r["candidate"]].append(r)
    for cand, rows in by_cand.items():
        # scales of derivative errors: median magnitude of the reference over the whole set
        scale = {}
        for q in ("p_rho", "p_e", "p_rhorho", "p_rhoe", "p_ee"):
            mags = [abs(r[q + "_ref"]) for r in rows if finite(r.get(q + "_ref"))]
            scale[q] = statistics.median(mags) if mags else float("nan")
        for r in rows:
            ss = r["set"]
            if finite(r["p"]) and finite(r["p_ref"]):
                e = abs(r["p"] - r["p_ref"]) / max(abs(r["p_ref"]), 1e3)
                out[cand]["p"].append(e)
                out[cand]["p:" + ss].append(e)
            if finite(r.get("T")) and finite(r.get("T_ref")):
                e = abs(r["T"] - r["T_ref"]) / r["T_ref"]
                out[cand]["T"].append(e)
            if finite(r["c2"]) and finite(r["c2_ref"]):
                e = abs(r["c2"] - r["c2_ref"]) / max(abs(r["c2_ref"]), 1e-30)
                out[cand]["c2"].append(e)
                out[cand]["c2:" + ss].append(e)
            for q in ("p_rho", "p_e"):
                if finite(r[q]) and finite(r[q + "_ref"]) and finite(scale[q]):
                    out[cand]["d"].append(abs(r[q] - r[q + "_ref"]) / max(scale[q], 1e-30))
            for q in ("p_rhorho", "p_rhoe", "p_ee"):
                if finite(r[q]) and finite(r[q + "_ref"]) and finite(scale[q]):
                    out[cand]["dd"].append(abs(r[q] - r[q + "_ref"]) / max(scale[q], 1e-30))
            if finite(r.get("ref_err")):
                out[cand]["ref_err"].append(r["ref_err"])
    return out


def fmt(x, nd=3):
    if not finite(x):
        return "n/a"
    return f"{x:.{nd}e}"


def g4(x):
    return f"{x:.4g}" if finite(x) else "n/a"


def section_cost(recs):
    lines = ["## Pointwise evaluation cost (ns per state evaluation, median, IQR in brackets)", ""]
    lines.append("| candidate | p | T | c^2 | full set |")
    lines.append("|---|---|---|---|---|")
    for r in recs:
        if r.get("kind") != "cost":
            continue

        def cell(k):
            v = r.get(k + "_ns")
            if not finite(v):
                return "n/a"
            lo, hi = r.get(k + "_q25_ns"), r.get(k + "_q75_ns")
            tail = f" [{lo:.4g}, {hi:.4g}]" if finite(lo) and finite(hi) else ""
            return f"{v:.4g}{tail}"

        lines.append(f"| {r['candidate']} | {cell('p')} | {cell('T')} | {cell('c2')} | {cell('full')} |")
    lines.append("")
    return lines


def section_accuracy(acc):
    lines = ["## Accuracy against the IF97 reference (identical states)", "",
             "The if97_reference row is a self-comparison (it is the reference), so its errors only show",
             "numerical noise of the adapter. Stand-in gates are informational, not candidate gates.", ""]
    lines.append("| candidate | quantity | max | p95 | gate tau_tight (p95 <= 1e-6) |")
    lines.append("|---|---|---|---|---|")
    summary = {}
    for cand in sorted(acc):
        for q in ("p", "T", "c2", "d", "dd"):
            vals = acc[cand].get(q, [])
            if not vals:
                continue
            p95 = pctl(vals, 0.95)
            mx = max(vals)
            ok = "pass" if p95 <= TAU_TIGHT else "fail"
            summary[(cand, q)] = p95
            lines.append(f"| {cand} | {q} | {fmt(mx)} | {fmt(p95)} | {ok} |")
    ref = [e for c in acc for e in acc[c].get("ref_err", [])]
    if ref:
        lines.append("")
        lines.append(f"Reference derivative error estimate (Richardson level difference, relative): max {fmt(max(ref))}.")
    lines.append("")
    return lines, summary


def section_solves(recs):
    lines = ["## Nonlinear solves (KINSOL defaults; robustness over seeded guesses)", ""]
    lines.append("| candidate | problem | N | Jv | converged/seeds | nominal iters | nominal lin iters | nominal time [ms] | median seed time [ms] | failure statuses |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    nominal = {}
    seeds = defaultdict(list)
    robust = {}
    for r in recs:
        if r.get("kind") == "solve":
            key = (r["candidate"], r["problem"], r["N"], r["jv"])
            if r["guess"] == "nominal":
                nominal[key] = r
            else:
                seeds[key].append(r)
        elif r.get("kind") == "robust":
            robust[(r["candidate"], r["problem"], r["N"], r["jv"])] = r
    for key in sorted(robust):
        rb = robust[key]
        nom = nominal.get(key, {})
        sd = seeds.get(key, [])
        times = [s["time_ms"] for s in sd if finite(s.get("time_ms"))]
        fails = defaultdict(int)
        for s in sd:
            if s["status"] != "converged":
                fails[s["status"]] += 1
        fstr = ", ".join(f"{k}: {v}" for k, v in sorted(fails.items())) or "none"
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {rb['converged']}/{rb['seeds']} | "
            f"{nom.get('nonlin_iters', 'n/a')} | {nom.get('lin_iters', 'n/a')} | "
            f"{g4(nom.get('time_ms'))} | {g4(statistics.median(times)) if times else 'n/a'} | {fstr} |"
        )
    lines.append("")
    return lines, robust, nominal


def section_cond_cost(recs):
    lines = ["## Jacobian conditioning and cost per residual plus Jv", ""]
    lines.append("| candidate | problem | N | rcond (nominal) | rcond (solution) | residual [ns] | Jv [ns] | residual + Jv [ns] |")
    lines.append("|---|---|---|---|---|---|---|---|")
    cond = defaultdict(dict)
    cost = {}
    for r in recs:
        if r.get("kind") == "cond":
            cond[(r["candidate"], r["problem"], r["N"])][r["point"]] = r["rcond"]
        elif r.get("kind") == "cost_problem":
            cost[(r["candidate"], r["problem"], r["N"])] = r
    for key in sorted(set(cond) | set(cost)):
        c = cond.get(key, {})
        k = cost.get(key, {})
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {fmt(c.get('nominal', float('nan')))} | "
            f"{fmt(c.get('solution', float('nan')))} | {g4(k.get('residual_ns'))} | "
            f"{g4(k.get('jv_ns'))} | {g4(k.get('residual_plus_jv_ns'))} |"
        )
    lines.append("")
    return lines, cost


def section_checks(recs):
    lines = ["## Harness self-checks (protocol section 6)", ""]
    lines.append("| candidate | check | value | threshold | pass |")
    lines.append("|---|---|---|---|---|")
    for r in recs:
        if r.get("kind") == "check":
            lines.append(f"| {r['candidate']} | {r['name']} | {fmt(r['value'])} | {r['threshold']} | {r['pass']} |")
    lines.append("")
    return lines


def _median_seed(recs, cand, prob, N, jv, field):
    vals = [r[field] for r in recs if r.get("kind") == "solve" and r["guess"] != "nominal"
            and r["candidate"] == cand and r["problem"] == prob and r["N"] == N and r["jv"] == jv
            and r["status"] == "converged" and finite(r.get(field))]
    return statistics.median(vals) if vals else float("nan")


def _pair_winner(a, b, facts):
    """Section 7 steps 3-5 for two candidates. facts[c] = dict of metrics. Returns (winner|'tie', step)."""
    fa, fb = facts[a], facts[b]
    for field, step in (("nonlin", "3 nonlinear iterations"), ("lin", "3 linear iterations")):
        x, y = fa[field], fb[field]
        if finite(x) and finite(y) and max(x, y) > 0 and abs(x - y) / max(x, y) > ITER_TIE:
            return (a if x < y else b), step
    x, y = fa["rcond"], fb["rcond"]
    if finite(x) and finite(y) and x > 0 and y > 0 and max(x, y) / min(x, y) > RCOND_FACTOR:
        return (a if x > y else b), "4 conditioning (rcond)"
    x, y = fa["cost"], fb["cost"]
    if finite(x) and finite(y) and abs(x - y) / max(x, y) > ITER_TIE:
        return (a if x < y else b), "5 cost per residual plus Jv"
    return "tie", "5 cost within tie band"


def decision(recs, acc_summary, robust, nominal, cost):
    """Section 7 for candidates only (stand-ins excluded). Gates, then steps 3-5 pairwise."""
    cands = sorted({r["candidate"] for r in recs if r.get("kind") == "cost"} - STANDINS)
    lines = ["## Decision (protocol section 7)", ""]
    if len(cands) < 2:
        lines.append(
            f"Not applicable: {len(cands)} candidate(s) present ({', '.join(cands) or 'none'}). "
            "Stand-ins are reported only. No winner is stated."
        )
        lines.append("")
        return lines
    acc_ok = {c: all(acc_summary.get((c, q), float("inf")) <= TAU_TIGHT for q in ("p", "c2", "d")) for c in cands}
    lines.append("Accuracy gate (p95 of p, c^2, derivative errors <= tau_tight): " +
                 ", ".join(f"{c}: {'pass' if acc_ok[c] else 'fail'}" for c in cands) + ".")
    lines.append("")
    lines.append("| problem | N | Jv | robust (both Jv gates) | candidates passing | result | decided at |")
    lines.append("|---|---|---|---|---|---|---|")
    keys = sorted({(k[1], k[2]) for k in robust})
    for prob, N in keys:
        for jv in ("FD", "AN"):
            rob = {}
            for c in cands:
                x = robust.get((c, prob, N, jv))
                rob[c] = x is not None and x["converged"] / max(x["seeds"], 1) >= ROBUST_GATE
            passing = [c for c in cands if acc_ok[c] and rob[c]]
            rob_txt = ", ".join(f"{c}: {'pass' if rob[c] else 'fail'}" for c in cands)
            if len(passing) < 2:
                lines.append(f"| {prob} | {N} | {jv} | {rob_txt} | {', '.join(passing) or 'none'} | "
                             "no comparison (fewer than two candidates pass) | - |")
                continue
            facts = {}
            for c in passing:
                cn = nominal.get((c, prob, N, jv), {})
                cst = cost.get((c, prob, N), {})
                facts[c] = {
                    "nonlin": _median_seed(recs, c, prob, N, jv, "nonlin_iters"),
                    "lin": _median_seed(recs, c, prob, N, jv, "lin_iters"),
                    "rcond": next((r["rcond"] for r in recs if r.get("kind") == "cond" and r["candidate"] == c
                                   and r["problem"] == prob and r["N"] == N and r["point"] == "nominal"), float("nan")),
                    "cost": cst.get("residual_plus_jv_ns", float("nan")),
                }
                _ = cn
            winner, step = _pair_winner(passing[0], passing[1], facts)
            lines.append(f"| {prob} | {N} | {jv} | {rob_txt} | {', '.join(passing)} | {winner} | {step} |")
    lines.append("")
    return lines


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    recs = load(argv[1])
    meta = next((r for r in recs if r.get("kind") == "meta"), {})
    out = ["# EOS benchmark report (L2-BM)", ""]
    out.append(f"States: {meta.get('states', 'n/a')} (skipped {meta.get('skipped', 'n/a')}); "
               f"seeds: {meta.get('seeds', 'n/a')} (reference: {meta.get('if97_seeds', 'n/a')}).")
    out.append("")
    out += section_cost(recs)
    acc = accuracy_errors(recs)
    sec, acc_summary = section_accuracy(acc)
    out += sec
    sec, robust, nominal = section_solves(recs)
    out += sec
    sec, cost = section_cond_cost(recs)
    out += sec
    out += section_checks(recs)
    robust_by_key = {k: v for k, v in robust.items()}
    out += decision(recs, acc_summary, robust_by_key, nominal, cost)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
