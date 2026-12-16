# SPDX-License-Identifier: MIT
"""Writer and reader of the EOS surrogate table format, version 1 (docs/eos/table-format.md)."""
from __future__ import annotations

import hashlib

import numpy as np

from model import ORDER, Patch, Phase

MAGIC = "STDG-EOS-TABLE 1"
FORMAT_VERSION = 1
PIECE_ORDER = [(sx, su) for sx in (-1, 0, 1) for su in (-1, 0, 1)]
REQUIRED_META = ("format_version", "if97_release", "if97_implementation", "generator", "command", "created",
                 "python", "numpy", "scipy", "sympy", "license", "spec", "sources", "domain_liquid", "domain_vapour",
                 "derivative_orders", "tolerances", "degrees", "geometry")


def fmt(x) -> str:
    return "%.17g" % float(x)


def nums(a) -> str:
    return " ".join(fmt(v) for v in np.ravel(a))


def write(path: str, kind: str, phases: list, meta: dict, errors: dict, checks: dict) -> str:
    """Write a table; returns the SHA-256 hex digest. errors[(phase, patch)] = dict;
    checks[phase] = list of (rho, z, status, jet10)."""
    data = render(kind, phases, meta, errors, checks)
    with open(path, "wb") as f:
        f.write(data)
    return data.split(b"\n")[1].split(b" ")[1].decode()


def render(kind: str, phases: list, meta: dict, errors: dict, checks: dict) -> bytes:
    """The complete file as bytes (magic, checksum line, body)."""
    L = []
    for k in REQUIRED_META:
        if k not in meta:
            raise KeyError(f"missing meta key {k}")
    for k, v in meta.items():
        L.append(f"meta {k} {' '.join(str(v).split())}")
    L.append(f"candidate {kind}")
    L.append("potential " + ("s_rho_e" if kind == "A" else "f_rho_T"))
    L.append("R 461.526")
    L.append(f"order {ORDER}")
    w = phases[0].weight
    L.append(f"weight {len(w)} {nums(w)}")
    L.append(f"nphase {len(phases)}")
    for ph in phases:
        L.append(f"phase {ph.name} {ph.coord} {len(ph.patches)}")
        for lo, hi in ph.bands:
            L.append(f"band {fmt(lo)} {fmt(hi)}")
        for P in ph.patches:
            L.append(f"patch {P.name} {P.source} {P.dens} {P.shear}")
            L.append(f"u_affine {fmt(P.u0)} {fmt(P.hu)}")
            L.append(f"carried {fmt(P.carried)}")
            L.append(f"dmax {fmt(P.dX)} {fmt(P.du)}")
            L.append(f"curve a {len(P.a)} {nums(P.a)}")
            L.append(f"curve w {len(P.w)} {nums(P.w)}")
            for nm, ext in (("a", P.a_ext), ("w", P.w_ext)):
                for s in (-1, 1):
                    L.append(f"curve_ext {nm} {s} {len(ext[s])} {nums(ext[s])}")
            L.append(f"w_gate {fmt(P.w_gate[-1])} {fmt(P.w_gate[1])}")
            for sx, su in PIECE_ORDER:
                g = P.pieces[sx, su]
                L.append(f"piece {sx} {su} {g.shape[0] - 1} {g.shape[1] - 1}")
                L.append(nums(g))
            e = errors.get((ph.name, P.name), {})
            if e:
                L.append("errors " + " ".join(f"{k} {fmt(v) if not isinstance(v, int) else v}" for k, v in e.items()))
            L.append("end patch")
        for rho, z, st, jet in checks.get(ph.name, []):
            L.append(f"check {fmt(rho)} {fmt(z)} {int(st)} {nums(jet)}")
        L.append("end phase")
    L.append("end")
    body = ("\n".join(L) + "\n").encode("utf-8")
    digest = hashlib.sha256(body).hexdigest()
    return (MAGIC + "\n" + f"sha256 {digest}\n").encode("utf-8") + body


RUN_META = ("generator", "created", "command")   # meta lines that legitimately differ between runs


def comparable_lines(data: bytes) -> list:
    """Lines of a table file except the checksum line and the run-dependent meta lines."""
    out = []
    for i, ln in enumerate(data.decode("utf-8").split("\n")):
        if i == 1 or any(ln.startswith(f"meta {k} ") or ln == f"meta {k}" for k in RUN_META):
            continue
        out.append(ln)
    return out


def read(path: str):
    """Parse a table file (with checksum verification). Returns (kind, phases, meta, errors, checks)."""
    raw = open(path, "rb").read()
    first = raw.index(b"\n")
    second = raw.index(b"\n", first + 1)
    if raw[:first].decode() != MAGIC:
        raise ValueError("bad magic/version")
    hdr = raw[first + 1:second].decode().split()
    if hdr[0] != "sha256" or hashlib.sha256(raw[second + 1:]).hexdigest() != hdr[1]:
        raise ValueError("checksum mismatch")
    lines = [ln for ln in raw[second + 1:].decode().split("\n") if ln and not ln.startswith("#")]
    meta, errors, checks, phases = {}, {}, {}, []
    kind, weight = None, None
    it = iter(lines)
    cur_phase, cur_patch = None, None
    for ln in it:
        f = ln.split(" ")
        key = f[0]
        if key == "meta":
            meta[f[1]] = " ".join(f[2:])
        elif key == "candidate":
            kind = f[1]
        elif key == "weight":
            weight = np.array([float(v) for v in f[2:]])
        elif key == "phase":
            cur_phase = Phase(f[1], kind, f[2], [], [], weight)
            phases.append(cur_phase)
            checks[f[1]] = []
        elif key == "band":
            cur_phase.bands.append((float(f[1]), float(f[2])))
        elif key == "patch":
            cur_patch = Patch(name=f[1], source=f[2], dens=f[3], shear=f[4], u0=0, hu=1, a=None, w=None,
                              carried=0, dX=1, du=1)
            cur_phase.patches.append(cur_patch)
        elif key == "u_affine":
            cur_patch.u0, cur_patch.hu = float(f[1]), float(f[2])
        elif key == "carried":
            cur_patch.carried = float(f[1])
        elif key == "dmax":
            cur_patch.dX, cur_patch.du = float(f[1]), float(f[2])
        elif key == "curve":
            setattr(cur_patch, f[1], np.array([float(v) for v in f[3:]]))
        elif key == "curve_ext":
            getattr(cur_patch, f[1] + "_ext")[int(f[2])] = np.array([float(v) for v in f[4:]])
        elif key == "w_gate":
            cur_patch.w_gate = {-1: float(f[1]), 1: float(f[2])}
        elif key == "piece":
            sx, su, n1, n2 = (int(v) for v in f[1:5])
            g = np.array([float(v) for v in next(it).split(" ")]).reshape(n1 + 1, n2 + 1)
            cur_patch.pieces[sx, su] = g
            if (sx, su) == (0, 0):
                cur_patch.c = g
        elif key == "errors":
            errors[(cur_phase.name, cur_patch.name)] = {f[i]: float(f[i + 1]) for i in range(1, len(f), 2)}
        elif key == "check":
            checks[cur_phase.name].append((float(f[1]), float(f[2]), int(f[3]), np.array([float(v) for v in f[4:]])))
    return kind, phases, meta, errors, checks
