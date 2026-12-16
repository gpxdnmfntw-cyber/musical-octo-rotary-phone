"""Reader and validator of the decay-heat data format, written from docs/theory/T4-point-kinetics.md section 3.2.

Standard library only. `load(path, m_max=0.0)` returns a dict and raises T4FormatError on any violation of the
load-time rules of section 3.2:

* records: format_version, title, source, placeholder, energy_convention, nuclide <name> energy_rec_J <E>,
  group <nuclide> <alpha> <lambda> [<alpha_sigma>], actinide capture_per_fission <r_c> U239 <e> <l> NP239 <e> <l>,
  capture_correction none | table <t> <G> ..., checksum sha256 <hex>;
* lambda > 0 (distinctness not required), alpha >= 0, alpha_sigma >= 0;
* per nuclide: eps_k = sum_j (alpha + m_max alpha_sigma)/lambda + r_c (e_U + e_Np) < E_rec,k under 'total'
  (eps_k = 0 under 'prompt_only');
* G > 0 in a capture-correction table;
* checksum: SHA-256 over the canonical text of all non-comment records preceding the checksum line (UTF-8, fields
  joined by one space, LF line ends, numbers as written).
"""

from __future__ import annotations

import hashlib
from pathlib import Path


class T4FormatError(ValueError):
    pass


SINGLE = ("format_version", "title", "source", "placeholder", "energy_convention")


def _num(tok: str, what: str) -> float:
    try:
        return float(tok)
    except ValueError:
        raise T4FormatError(f"{what}: not a number: {tok!r}") from None


def load(path: Path, m_max: float = 0.0, allow_placeholder: bool = False) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    rec: dict = {"nuclides": {}, "actinide": None, "capture_correction": None, "checksum_ok": None}
    canonical: list[str] = []
    for lineno, raw in enumerate(text.split("\n"), 1):
        body = raw.split("#", 1)[0].strip()
        if not body:
            continue
        f = body.split()
        key, args = f[0], f[1:]
        where = f"{path}:{lineno}"
        if key == "checksum":
            if len(args) != 2 or args[0] != "sha256":
                raise T4FormatError(f"{where}: checksum must be 'checksum sha256 <hex>'")
            digest = hashlib.sha256("".join(c + "\n" for c in canonical).encode("utf-8")).hexdigest()
            if digest != args[1].lower():
                raise T4FormatError(f"{where}: checksum mismatch")
            rec["checksum_ok"] = True
            canonical.append(" ".join(f))
            continue
        canonical.append(" ".join(f))
        if key in SINGLE:
            if key in rec:
                raise T4FormatError(f"{where}: duplicate {key}")
            rec[key] = " ".join(args)
        elif key == "nuclide":
            if len(args) != 3 or args[1] != "energy_rec_J":
                raise T4FormatError(f"{where}: nuclide record must be 'nuclide <name> energy_rec_J <E>'")
            if args[0] in rec["nuclides"]:
                raise T4FormatError(f"{where}: duplicate nuclide {args[0]}")
            rec["nuclides"][args[0]] = {"energy_rec_J": _num(args[2], where), "groups": []}
        elif key == "group":
            if len(args) not in (3, 4):
                raise T4FormatError(f"{where}: group record must have 3 or 4 fields")
            if args[0] not in rec["nuclides"]:
                raise T4FormatError(f"{where}: group for undeclared nuclide {args[0]}")
            a, lam = _num(args[1], where), _num(args[2], where)
            s = _num(args[3], where) if len(args) == 4 else 0.0
            if not lam > 0:
                raise T4FormatError(f"{where}: lambda must be > 0")
            if a < 0 or s < 0:
                raise T4FormatError(f"{where}: alpha and alpha_sigma must be >= 0")
            rec["nuclides"][args[0]]["groups"].append((a, lam, s))
        elif key == "actinide":
            if len(args) != 8 or args[0] != "capture_per_fission" or args[2] != "U239" or args[5] != "NP239":
                raise T4FormatError(f"{where}: malformed actinide record")
            rec["actinide"] = {"r_c": _num(args[1], where), "e_U": _num(args[3], where),
                               "lam_U": _num(args[4], where), "e_Np": _num(args[6], where),
                               "lam_Np": _num(args[7], where)}
        elif key == "capture_correction":
            if args == ["none"]:
                rec["capture_correction"] = None
            elif args and args[0] == "table" and len(args) >= 3 and len(args) % 2 == 1:
                tab = [(_num(args[i], where), _num(args[i + 1], where)) for i in range(1, len(args), 2)]
                if any(g <= 0 for _, g in tab):
                    raise T4FormatError(f"{where}: G must be > 0")
                rec["capture_correction"] = tab
            else:
                raise T4FormatError(f"{where}: malformed capture_correction record")
        else:
            raise T4FormatError(f"{where}: unknown key {key!r}")

    for k in SINGLE:
        if k not in rec:
            raise T4FormatError(f"{path}: missing {k}")
    if rec["format_version"] != "1":
        raise T4FormatError(f"{path}: unsupported format_version {rec['format_version']}")
    if rec["placeholder"] not in ("yes", "no"):
        raise T4FormatError(f"{path}: placeholder must be yes|no")
    if rec["placeholder"] == "yes" and not allow_placeholder:
        raise T4FormatError(f"{path}: placeholder data refused")
    if rec["energy_convention"] not in ("total", "prompt_only"):
        raise T4FormatError(f"{path}: energy_convention must be total|prompt_only")
    if not rec["nuclides"]:
        raise T4FormatError(f"{path}: no nuclide record")
    act = rec["actinide"]
    e_act = act["r_c"] * (act["e_U"] + act["e_Np"]) if act else 0.0
    for name, nd in rec["nuclides"].items():
        if not nd["groups"]:
            raise T4FormatError(f"{path}: nuclide {name} has no groups")
        if rec["energy_convention"] == "total":
            eps = sum((a + m_max * s) / lam for a, lam, s in nd["groups"]) + e_act
            if not eps < nd["energy_rec_J"]:
                raise T4FormatError(f"{path}: energy check failed for {name}: {eps} >= {nd['energy_rec_J']}")
    return rec
