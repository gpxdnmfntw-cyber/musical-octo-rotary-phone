#!/usr/bin/env python3
"""Term-by-term check of the IF97 coefficient tables in src/eos/if97_coefficients.hpp
against the independent transcription in the `iapws` Python package (PyPI).

Usage:  python3 tools/if97/check_coefficients.py [path/to/if97_coefficients.hpp]
Needs:  pip install iapws numpy
Exit status 0 iff every coefficient (n, I, J) matches exactly.
Development-time tool only: iapws (GPL-3.0) is imported as an external reference; no
code or data of it is copied into the repository or linked into any artefact.
"""
import re
import sys
from pathlib import Path

import numpy as np
from iapws import _iapws97Constants as K
from iapws import iapws97

HDR = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__file__).resolve().parents[2] / "src" / "eos" / "if97_coefficients.hpp")
TEXT = HDR.read_text()

NUM = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"


def block(name):
    m = re.search(r"\b" + name + r"\{\{?(.*?)\}\}?;", TEXT, re.S)
    if not m:
        raise SystemExit(f"table {name} not found")
    return m.group(1)


def terms(name):
    return [(int(a), int(b), float(c)) for a, b, c in
            re.findall(r"\{\s*(-?\d+),\s*(-?\d+),\s*(" + NUM + r")\s*\}", block(name))]


def ideal(name):
    return [(int(a), float(b)) for a, b in
            re.findall(r"\{\s*(-?\d+),\s*(" + NUM + r")\s*\}", block(name))]


def plain(name):
    return [float(x) for x in re.findall(NUM, block(name))]


def scalar(name):
    m = re.search(r"\b" + name + r"\s*=\s*(" + NUM + r")\s*;", TEXT)
    return float(m.group(1))


failures = 0


def compare(label, mine, ref):
    global failures
    mine = [tuple(x) if isinstance(x, (tuple, list)) else (x,) for x in mine]
    ref = [tuple(x) if isinstance(x, (tuple, list)) else (x,) for x in ref]
    ok = len(mine) == len(ref) and all(
        all(float(a) == float(b) for a, b in zip(m, r)) for m, r in zip(mine, ref))
    print(f"{label:34s} {len(mine):3d} terms  {'OK' if ok else 'MISMATCH'}")
    if not ok:
        failures += 1
        for k, (m, r) in enumerate(zip(mine, ref)):
            if m != r:
                print(f"   term {k + 1}: mine {m}  ref {r}")
        if len(mine) != len(ref):
            print(f"   length mine {len(mine)} ref {len(ref)}")


def zipref(I, J, n):
    return [(int(a), int(b), float(c)) for a, b, c in zip(I, J, n)]


# Region 1
compare("region 1 (Table 2)", terms("r1"), zipref(K.Region1_Li, K.Region1_Lj, K.Region1_n))
# Region 2 ideal and residual
compare("region 2 ideal (Table 10)", ideal("r2_ideal"),
        [(int(a), float(b)) for a, b in zip(K.Region2_cp0_Jo, K.Region2_cp0_no)])
compare("region 2 residual (Table 11)", terms("r2_res"),
        zipref(K.Region2_Li, K.Region2_Lj, K.Region2_n))
# Region 2 metastable
compare("region 2 meta n0_1, n0_2", [scalar("r2m_n01"), scalar("r2m_n02")],
        [float(x) for x in K.Region2_cp0_no_meta[:2]])
compare("region 2 meta ideal n0_3..9", [float(x) for x in K.Region2_cp0_no[2:]],
        [float(x) for x in K.Region2_cp0_no_meta[2:]])
compare("region 2 meta residual (Table 16)", terms("r2m_res"),
        zipref(K.Region2_Ir_m, K.Region2_Jr_m, K.Region2_nr_m))
# Region 3: iapws stores n1 (ln delta) as the first entry
compare("region 3 terms 2..40 (Table 30)", terms("r3"),
        zipref(K.Region3_Li, K.Region3_Lj, K.Region3_n))
# Region 5
compare("region 5 ideal (Table 37)", ideal("r5_ideal"),
        [(int(a), float(b)) for a, b in zip(K.Region5_cp0_Jo, K.Region5_cp0_no)])
compare("region 5 residual (Table 38)", terms("r5_res"),
        zipref(K.Region5_Li, K.Region5_Lj, K.Region5_n))


# Region 4 and B23: the iapws package keeps these inside functions; read the numeric
# constants of the function code objects and match every coefficient by value.
def code_consts(f):
    out = set()
    for c in f.__code__.co_consts:
        for x in (c if isinstance(c, tuple) else (c,)):
            if isinstance(x, float):
                out.add(float(x))
    return out


def contained(label, mine, pool):
    global failures
    missing = [x for x in mine if x not in pool]
    print(f"{label:34s} {len(mine):3d} coefs  {'OK' if not missing else 'MISMATCH'}")
    if missing:
        failures += 1
        print("   not found in reference:", missing)


r4 = plain("r4")
contained("region 4 p_s(T) (Table 34)", r4, code_consts(iapws97._PSat_T))
contained("region 4 T_s(p) (Table 34)", r4, code_consts(iapws97._TSat_P))
contained("region 3 n1 (Table 30)", [scalar("r3_n1")], code_consts(iapws97._Region3))
b23 = plain("b23")
contained("B23 p(T) n1..n3 (Table 1)", b23[:3], code_consts(iapws97._P23_T))
contained("B23 T(p) n3, n4 (Table 1)", b23[2:4], code_consts(iapws97._t_P))
# n5: iapws stores it truncated to 12 significant digits (13.9188397787). Check it to
# that precision, and check that n4, n5 equal the values implied by n1..n3 (Eq. 6 is
# the exact inverse of the quadratic Eq. 5: n4 = -n2/(2 n3), n5 = n1 - n2^2/(4 n3)).
n5ref = [x for x in code_consts(iapws97._t_P) if 13 < x < 14][0]
n1, n2, n3, n4, n5 = b23
for label, ok in (
        ("B23 n5 vs iapws (12 digits)", abs(n5 - n5ref) <= 5e-11 * n5),
        ("B23 n4 = -n2/(2 n3)", abs(n4 + n2 / (2 * n3)) <= 1e-12 * n4),
        ("B23 n5 = n1 - n2^2/(4 n3)", abs(n5 - (n1 - n2 * n2 / (4 * n3))) <= 2e-12 * n5)):
    print(f"{label:34s}            {'OK' if ok else 'MISMATCH'}")
    failures += 0 if ok else 1

# Sanity: total number of coefficients checked
print("total failures:", failures)
sys.exit(1 if failures else 0)
