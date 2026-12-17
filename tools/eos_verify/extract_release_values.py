#!/usr/bin/env python3
"""Extract the computer-program verification values of the IAPWS-IF97 release (R7-97(2012))
from the official PDF into CSV files read by tests/eos_surrogate.

The values are read from the release itself (not typed in): the script downloads the PDF from
iapws.org (or uses --pdf), converts it with `pdftotext -layout`, parses Tables 5, 15, 18, 33, 35,
36, 42 (verification values), Table 1 / Eqs. (5)-(6) (B23 check point), Table 43 and 44 (documented
inconsistencies between basic equations, used to derive tolerances) and writes

    <out>/iapws_r7_97_states.csv    one row per verification state
    <out>/iapws_r7_97_scalars.csv   key,value pairs (Tables 35, 36, B23, 43, 44)

D30 (ADR 0030 section 1.3): the release states no redistribution terms, so these files are NOT
committed. CMake runs this script as the ctest fixture `eos_verify_release_extract` and writes them
into the build tree when -DSTDG_IAPWS_R7_97_PDF=<path> is given; the repository holds only the
citation, this script (the transcription instructions), the file format above and the SHA-256 of
the PDF.

Usage:  python3 -I tools/eos_verify/extract_release_values.py [--pdf FILE] --out DIR [--check] [--require-pinned]
`--check` re-extracts and fails if the files in DIR differ; `--require-pinned` fails if the PDF is
not the pinned one (SHA256 below).
Requires: pdftotext (poppler-utils). Source: https://iapws.org/technical-guidance/release/IF97-Rev
"""
import argparse
import hashlib
import pathlib
import re
import subprocess
import sys
import tempfile
import urllib.request

URL = "https://iapws.org/technical-guidance/release/IF97-Rev.download"
SHA256 = "c92f887e989cbf074af1fa982083dc54195d57691eab4fbc950ef6098d4cf1f4"

MINUS = "–−-"
NUM = re.compile(r"(?<![\w.])(\d\.\d{3}(?: \d{3})*)(?: × 10([" + MINUS + r"]?\d*))?")


def parse_number(mant: str, exp: str, line_above: str, col_end: int) -> float:
    m = float(mant.replace(" ", ""))
    if exp is None:
        return m
    exp = exp.replace("–", "-").replace("−", "-")
    if exp in ("", "-"):
        # exponent printed as a superscript on the line above (pdftotext layout artefact)
        cand = sorted((mm for mm in re.finditer(r"[-" + MINUS + r"]?\d+", line_above)
                       if -1 <= mm.start() - col_end <= 7), key=lambda mm: abs(mm.start() - col_end - 3))
        if not cand:
            raise ValueError(f"no exponent found above column {col_end}: {line_above!r}")
        exp = cand[0].group(0).replace("–", "-").replace("−", "-")
    return m * 10.0 ** int(exp)


def row_values(lines, i):
    """All numbers of data row lines[i] (mantissa x 10^exp), exponent from the line above if split."""
    line = lines[i]
    out = []
    for mm in NUM.finditer(line):
        mant, exp = mm.group(1), mm.group(2)
        above = lines[i - 1] if i > 0 else ""
        out.append(parse_number(mant, exp, above, mm.end()))
    return out


def find_table(lines, label, start=0):
    for i in range(start, len(lines)):
        if re.match(rf"\s*Table {label}\.", lines[i]) and "Thermodynamic property values" in lines[i] or \
           re.match(rf"\s*Table {label}\.", lines[i]) and label in ("35", "36") and ("Saturation" in lines[i]):
            return i
    raise ValueError(f"Table {label} not found")


def parse_state_table(lines, label, region_label):
    i0 = find_table(lines, label)
    block = lines[i0:i0 + 22]
    # conditions: first two non-empty lines after the title
    cond = [l for l in block[1:8] if re.search(r"T\s*=", l) or re.search(r"(p||rho)\s*=", l) or re.search(r"=\s*\d+\s*kg", l)]
    Ts = [float(x.replace(" ", "")) for x in re.findall(r"T\s*=\s*([\d. ]+?)\s*K", cond[0])]
    second = cond[1]
    ps = re.findall(r"p\s*=\s*([\d.]+)\s*MPa", second)
    rhos = re.findall(r"=\s*([\d.]+)\s*kg", second)
    rows = {}
    for k, l in enumerate(block):
        mm = re.match(r"\s*(v|h|u|s|cp|w|p)\s*/", l)
        if mm:
            rows[mm.group(1)] = row_values(block, k)
    n = len(Ts)
    out = []
    for c in range(n):
        d = {"table": f"T{label}", "region": region_label, "T_K": Ts[c]}
        d["p_MPa"] = float(ps[c]) if ps else None
        d["rho"] = float(rhos[c]) if rhos else None
        for key in ("v", "h", "u", "s", "cp", "w"):
            if key in rows:
                d[key] = rows[key][c]
        if "p" in rows:
            d["p_MPa"] = rows["p"][c]
        out.append(d)
    return out


def parse_scalar_table(lines, label, kind):
    i0 = find_table(lines, label)
    out = []
    for l in lines[i0:i0 + 14]:
        m = re.match(r"\s*([\d.]+)\s+(0\.\d{3}(?: \d{3})*)(?: × 10([" + MINUS + r"]?\d+))?\s*$", l)
        if m:
            x = float(m.group(1))
            y = float(m.group(2).replace(" ", ""))
            if m.group(3):
                y *= 10.0 ** int(m.group(3).replace("–", "-").replace("−", "-"))
            out.append((x, y))
    return out


def parse_b23(lines):
    for l in lines:
        m = re.search(r"T = 0\.623 150 000\s+\S\s+10(\d) K , p = (0\.165 291 643)\s+\S\s+10(\d) MPa", l)
        if m:
            return 623.15, float(m.group(2).replace(" ", "")) * 10.0 ** int(m.group(3))
    raise ValueError("B23 check point not found")


def tail_floats(line):
    s = re.sub(r"(?<=\d)[a-z]\b", "", re.sub(r"[\uf000-\uf8ff\u2044]", "", line))
    return [float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", s)]


def parse_table43_44(lines):
    lines = [re.sub(r"[\uf000-\uf8ff\u2044]", "", l) for l in lines]
    scal = {}
    i43 = next(i for i, l in enumerate(lines) if re.match(r"\s*Table 43\.\s+Inconsistencies", l))
    i44 = next(i for i, l in enumerate(lines) if re.match(r"\s*Table 44\.\s+Inconsistencies", l))
    labels43 = [("v_pct", r"^\s*v/%"), ("h", r"^\s*h/\(kJ"), ("cp_pct", r"^\s*cp/%"), ("s", r"^\s*s/\(J"),
                ("g", r"^\s*g/\(kJ"), ("w_pct", r"^\s*w/%")]
    cols43 = ["prague", "r13_max", "r13_rms", "r23_max", "r23_rms", "r25_max", "r25_rms"]
    for i in range(i43, i43 + 30):
        for name, pat in labels43:
            if re.match(pat, lines[i]):
                vals = tail_floats(lines[i])
                vals = vals[-7:]
                if len(vals) == 7:
                    for c, v in zip(cols43, vals):
                        scal[f"T43.{name}.{c}"] = v
    labels44 = [("ps_pct", r"^\s*ps/%"), ("Ts_pct", r"^\s*Ts/%"), ("g", r"^\s*g/\(kJ")]
    cols44 = ["prague", "le623_max", "le623_rms", "ge623_max", "ge623_rms", "at623"]
    for i in range(i44, i44 + 30):
        for name, pat in labels44:
            if re.match(pat, lines[i]):
                vals = tail_floats(lines[i])[-6:]
                if len(vals) == 6:
                    for c, v in zip(cols44, vals):
                        scal[f"T44.{name}.{c}"] = v
    return scal


def extract(pdf: pathlib.Path):
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    lines = txt.splitlines()
    states = []
    for label, reg in (("5", 1), ("15", 2), ("18", 6), ("33", 3), ("42", 5)):
        states += parse_state_table(lines, label, reg)
    scal = {}
    for x, y in parse_scalar_table(lines, "35", "ps"):
        scal[f"T35.psat_MPa.T={x:g}"] = y
    for x, y in parse_scalar_table(lines, "36", "Ts"):
        scal[f"T36.Tsat_K.p_MPa={x:g}"] = y
    T, p = parse_b23(lines)
    scal["B23.T_K"] = T
    scal["B23.p_MPa"] = p
    scal.update(parse_table43_44(lines))
    return states, scal


def render(states, scal, sha):
    head = ["# Verification values of IAPWS R7-97(2012) (Revised Release on IF97), extracted by",
            "# tools/eos_verify/extract_release_values.py from the official release (iapws.org),",
            f"# source PDF sha256 {sha}",
            "# units: T K, p MPa, rho kg/m3, v m3/kg, h/u kJ/kg, s/cp kJ/(kg K), w m/s; empty = not given"]
    cols = ["table", "region", "T_K", "p_MPa", "rho", "v", "h", "u", "s", "cp", "w"]
    s_lines = head + [",".join(cols)]
    for d in states:
        s_lines.append(",".join("" if d.get(c) is None else (str(d[c]) if isinstance(d[c], (int, str)) else repr(d[c])) for c in cols))
    k_lines = head[:3] + ["key,value"] + [f"{k},{v!r}" for k, v in scal.items()]
    return "\n".join(s_lines) + "\n", "\n".join(k_lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf")
    ap.add_argument("--out", required=True, help="output directory (a build directory, not the source tree: D30)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--require-pinned", action="store_true", help="fail if the PDF SHA-256 is not the pinned one")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        pdf = pathlib.Path(a.pdf) if a.pdf else pathlib.Path(td) / "R7-97.pdf"
        if not a.pdf:
            urllib.request.urlretrieve(URL, pdf)
        sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if sha != SHA256:
            print(f"WARNING: PDF sha256 {sha} differs from the pinned release ({SHA256})", file=sys.stderr)
            if a.require_pinned:
                return 1
        states, scal = extract(pdf)
    s_txt, k_txt = render(states, scal, sha)
    out = pathlib.Path(a.out)
    if a.check:
        ok = (out / "iapws_r7_97_states.csv").read_text() == s_txt and (out / "iapws_r7_97_scalars.csv").read_text() == k_txt
        print("release value files match" if ok else "release value files DIFFER")
        return 0 if ok else 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "iapws_r7_97_states.csv").write_text(s_txt)
    (out / "iapws_r7_97_scalars.csv").write_text(k_txt)
    print(f"{len(states)} states, {len(scal)} scalars written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
