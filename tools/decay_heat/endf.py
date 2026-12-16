"""Minimal ENDF-6 readers for the records the decay-heat summation needs.

Only three record types are read, all as defined in the ENDF-6 Formats Manual (ENDF-102):

* MF=8, MT=457  radioactive decay data (half-life, average decay energies, decay modes),
* MF=8, MT=454  independent fission-product yields (MT=459 cumulative yields, same layout),
* MF=1, MT=458  components of the energy release in fission.

Everything else in a file is skipped. Energies are returned in eV, times in s.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

_FLOAT = re.compile(r"^([+-]?\d*\.?\d*)([+-]\d+)$")


def _f(s: str) -> float:
    """Parse an 11-column ENDF real ('1.234567+5', '1.23-19', ' 0.0', blank)."""
    s = s.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        m = _FLOAT.match(s.replace(" ", ""))
        if not m:
            raise ValueError(f"not an ENDF real: {s!r}")
        return float(m.group(1) + "e" + m.group(2))


def _i(s: str) -> int:
    s = s.strip()
    return int(s) if s else 0


def _section(path: Path, mf: int, mt: int) -> list[str]:
    """All lines of section (MF, MT) of the (first) material in an ENDF file, SEND excluded."""
    out = []
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        for line in fh:
            if len(line) < 75:
                continue
            try:
                lmf, lmt = int(line[70:72]), int(line[72:75])
            except ValueError:
                continue
            if lmf == mf and lmt == mt:
                out.append(line)
            elif out:
                break
    return out


class _Reader:
    """Sequential reader of CONT/LIST/TAB1 records of one section."""

    def __init__(self, lines: list[str]):
        self.lines = lines
        self.pos = 0

    def cont(self):
        ln = self.lines[self.pos]
        self.pos += 1
        return (_f(ln[0:11]), _f(ln[11:22]), _i(ln[22:33]), _i(ln[33:44]), _i(ln[44:55]), _i(ln[55:66]))

    def values(self, n: int) -> list[float]:
        vals: list[float] = []
        while len(vals) < n:
            ln = self.lines[self.pos]
            self.pos += 1
            for k in range(6):
                if len(vals) < n:
                    vals.append(_f(ln[11 * k: 11 * k + 11]))
        return vals

    def list_record(self):
        c1, c2, l1, l2, npl, n2 = self.cont()
        return (c1, c2, l1, l2, npl, n2), self.values(npl)

    def tab1(self):
        c1, c2, l1, l2, nr, np_ = self.cont()
        ints = self.values(2 * nr)  # interpolation table (read as reals, unused beyond lin-lin)
        xy = self.values(2 * np_)
        return (c1, c2, l1, l2), [int(v) for v in ints], xy[0::2], xy[1::2]


# --------------------------------------------------------------------------- decay data
@dataclass
class DecayMode:
    rtyp: float  # decay type, e.g. 1.0 beta-, 1.5 beta- then n, 3.0 IT
    rfs: int  # isomeric state of the product
    q: float  # eV
    br: float
    dbr: float


@dataclass
class DecayData:
    za: int
    liso: int  # isomer number (0 ground, 1 first isomer, ...)
    lis: int  # excited-state number
    stable: bool
    half_life: float  # s (inf if stable)
    d_half_life: float
    e_lp: float  # mean light-particle energy per decay (beta-, beta+, e-), eV
    e_em: float  # mean electromagnetic energy per decay (gamma, X-ray, annihilation), eV
    e_hp: float  # mean heavy-particle energy per decay (alpha, n, p, recoil), eV
    d_e_lp: float
    d_e_em: float
    d_e_hp: float
    modes: list[DecayMode] = field(default_factory=list)

    @property
    def key(self) -> tuple[int, int]:
        return (self.za, self.liso)

    @property
    def lam(self) -> float:
        return 0.0 if self.stable else math.log(2.0) / self.half_life


def read_decay(path: Path) -> DecayData:
    lines = _section(path, 8, 457)
    if not lines:
        raise ValueError(f"{path}: no MF8/MT457")
    r = _Reader(lines)
    za, _awr, lis, liso, nst, _nsp = r.cont()
    (t12, dt12, _l1, _l2, nc2, _n2), e = r.list_record()
    e_lp, de_lp, e_em, de_em, e_hp, de_hp = (e + [0.0] * 6)[:6]
    (_spi, _par, _l1, _l2, _npl, ndk), dm = r.list_record()
    modes = []
    if nst == 0:
        for k in range(ndk):
            rtyp, rfs, q, _dq, br, dbr = dm[6 * k: 6 * k + 6]
            modes.append(DecayMode(rtyp=rtyp, rfs=int(round(rfs)), q=q, br=br, dbr=dbr))
    stable = nst == 1 or t12 <= 0.0
    return DecayData(za=int(round(za)), liso=liso, lis=lis, stable=stable,
                     half_life=math.inf if stable else t12, d_half_life=dt12,
                     e_lp=e_lp, e_em=e_em, e_hp=e_hp, d_e_lp=de_lp, d_e_em=de_em, d_e_hp=de_hp,
                     modes=modes)


def product_za(za: int, rtyp: float) -> int | None:
    """ZA of the product of a (possibly multi-step) decay type; None for spontaneous fission."""
    z, a = divmod(za, 1000)
    digits = f"{rtyp:.6f}".rstrip("0").replace(".", "")
    for d in digits:
        if d == "1":  # beta-
            z += 1
        elif d == "2":  # beta+ / EC
            z -= 1
        elif d == "3":  # IT
            pass
        elif d == "4":  # alpha
            z -= 2
            a -= 4
        elif d == "5":  # neutron
            a -= 1
        elif d == "6":  # spontaneous fission
            return None
        elif d == "7":  # proton
            z -= 1
            a -= 1
        elif d == "0":  # gamma (no change)
            pass
        else:
            raise ValueError(f"unknown decay type {rtyp}")
    return 1000 * z + a


# --------------------------------------------------------------------------- yields
@dataclass
class YieldSet:
    energy: float  # incident neutron energy, eV
    values: dict[tuple[int, int], tuple[float, float]]  # (ZA, state) -> (yield, 1-sigma)


def read_yields(path: Path, mt: int = 454) -> list[YieldSet]:
    lines = _section(path, 8, mt)
    if not lines:
        raise ValueError(f"{path}: no MF8/MT{mt}")
    r = _Reader(lines)
    _za, _awr, le1, _l2, _n1, _n2 = r.cont()
    out = []
    for _ in range(le1):
        (e, _c2, _l1, _l2, _npl, nfp), v = r.list_record()
        vals: dict[tuple[int, int], tuple[float, float]] = {}
        for k in range(nfp):
            zafp, fps, y, dy = v[4 * k: 4 * k + 4]
            key = (int(round(zafp)), int(round(fps)))
            y0, dy0 = vals.get(key, (0.0, 0.0))
            vals[key] = (y0 + y, math.hypot(dy0, dy))
        out.append(YieldSet(energy=e, values=vals))
    return out


# --------------------------------------------------------------------------- fission energy
_COMPONENTS = ("EFR", "ENP", "END", "EGP", "EGD", "EB", "ENU", "ER", "ET")


def read_fission_energy(path: Path, energy: float) -> dict[str, float]:
    """Components of the energy release in fission (MF1/MT458) at incident energy `energy` [eV].

    LFC=0: polynomial in E (NPLY+1 terms per component). LFC=1: the constant (NPLY=0) values,
    with the components listed by IFC replaced by tabulated functions of E (lin-lin here).
    ER is recomputed as EFR+ENP+END+EGP+EGD+EB (total less neutrinos) for consistency.
    """
    lines = _section(path, 1, 458)
    if not lines:
        raise ValueError(f"{path}: no MF1/MT458")
    r = _Reader(lines)
    _za, _awr, _l1, lfc, _n1, nfc = r.cont()
    (_c1, _c2, _l1, nply, _npl, _n2), v = r.list_record()
    comp = {}
    for i, name in enumerate(_COMPONENTS):
        coeffs = [v[18 * p + 2 * i] for p in range(nply + 1)]
        comp[name] = sum(c * energy ** p for p, c in enumerate(coeffs))
    if lfc == 1:
        seen = set()
        for _ in range(nfc):
            (_c1, _c2, _ldrv, ifc), _ints, x, y = r.tab1()
            name = _COMPONENTS[ifc - 1]
            if name not in seen:  # first table of a component wins
                comp[name] = _interp(x, y, energy)
                seen.add(name)
    comp["ER"] = sum(comp[k] for k in ("EFR", "ENP", "END", "EGP", "EGD", "EB"))
    comp["ET"] = comp["ER"] + comp["ENU"]
    return comp


def _interp(x: list[float], y: list[float], e: float) -> float:
    if e <= x[0]:
        return y[0]
    for k in range(1, len(x)):
        if e <= x[k]:
            w = (e - x[k - 1]) / (x[k] - x[k - 1])
            return y[k - 1] + w * (y[k] - y[k - 1])
    return y[-1]


def library_id(path: Path) -> str:
    """The library identification line of MF1/MT451 (e.g. '----ENDF/B-VIII.0 Material 1800')."""
    for line in _section(path, 1, 451)[:12]:
        if line.startswith("----"):
            return line[:66].strip("- ").strip()
    return "unknown"
