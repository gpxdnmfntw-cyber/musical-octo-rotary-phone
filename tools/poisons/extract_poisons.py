"""Re-derive the constants of include/stdg/kinetics/poison_data.hpp from ENDF/B-VIII.0 and check the header.

Usage (ENDF directory as produced by tools/decay_heat/fetch.py; the neutron files n-054_Xe_135.endf and
n-062_Sm_149.endf must be extracted from ENDF-B-VIII.0_neutrons.zip as well):

    python3 -I tools/poisons/extract_poisons.py <endf_dir> include/stdg/kinetics/poison_data.hpp

Reuses the ENDF readers of tools/decay_heat/endf.py. Exits non-zero if a header value differs from the library.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decay_heat"))
import endf  # noqa: E402


def mt451_capture(path: Path) -> float:
    """2200 m/s capture cross section [b] quoted in the MF1/MT451 description text."""
    for line in endf._section(path, 1, 451):
        m = re.match(r"\s*Capture\s+([0-9.Ee+-]+)", line[:66], re.IGNORECASE)
        if m:
            return float(m.group(1))
    raise ValueError(f"{path}: no capture line in MT451")


def main() -> int:
    root, header = Path(sys.argv[1]), Path(sys.argv[2])
    dec, nfy, neu = root / "ENDF-B-VIII.0_decay", root / "ENDF-B-VIII.0_nfy", root / "ENDF-B-VIII.0_neutrons"
    lib = {
        "half_life_I135": endf.read_decay(dec / "dec-053_I_135.endf").half_life,
        "half_life_Xe135": endf.read_decay(dec / "dec-054_Xe_135.endf").half_life,
        "half_life_Pm149": endf.read_decay(dec / "dec-061_Pm_149.endf").half_life,
    }
    cum = [s for s in endf.read_yields(nfy / "nfy-092_U_235.endf", 459) if abs(s.energy - 0.0253) < 1e-9][0]
    lib["cum_yield_U235_I135"] = cum.values[(53135, 0)][0]
    lib["cum_yield_U235_Xe135"] = cum.values[(54135, 0)][0]
    lib["cum_yield_U235_Pm149"] = cum.values[(61149, 0)][0]
    r = endf._Reader(endf._section(neu / "n-092_U_235.endf", 1, 452))
    _za, _awr, _l1, lnu, _n1, _n2 = r.cont()
    assert lnu == 2, "tabulated nu-bar expected"
    _c, _ints, x, y = r.tab1()
    lib["nu_U235_thermal"] = endf._interp(x, y, 0.0253)
    lib["sigma_c_2200_Xe135"] = mt451_capture(neu / "n-054_Xe_135.endf") * 1e-24
    lib["sigma_c_2200_Sm149"] = mt451_capture(neu / "n-062_Sm_149.endf") * 1e-24

    text = header.read_text()
    bad = 0
    for name, val in lib.items():
        m = re.search(rf"double {name} = ([0-9.eE+-]+)(?: \* 1e-24)?;", text)
        if not m:
            print(f"MISSING {name}")
            bad += 1
            continue
        hv = float(m.group(1)) * (1e-24 if "sigma" in name else 1.0)
        ok = abs(hv - val) <= 1e-12 * abs(val)
        print(f"{'OK  ' if ok else 'DIFF'} {name}: header {hv:.9g}, ENDF/B-VIII.0 {val:.9g}")
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
