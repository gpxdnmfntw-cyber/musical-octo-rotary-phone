"""Parse every committed decay-heat data file with the T4 section 3.2 reader (t4format.py) and check it.

    python3 -I test_t4format.py [data_dir]        (standard library only; exit code 0 = pass)

Checks: the file loads (all load-time rules incl. checksum), has exactly one nuclide, 'placeholder no', a checksum,
and the total files carry the actinide record. Negative tests: a corrupted checksum, a negative alpha, a non-positive
lambda and a violated energy check are each rejected.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t4format import T4FormatError, load  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data" / "decay_heat"


def must_fail(text: str, why: str) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "bad.txt"
        p.write_text(text)
        try:
            load(p)
        except T4FormatError:
            return True
    print(f"FAIL  not rejected: {why}")
    return False


def main(data: Path) -> int:
    files = sorted(data.glob("*.txt")) + sorted((data / "components").glob("*.txt"))
    files = [f for f in files if f.name not in ("fit_report.txt", "validation_report.txt")]
    ok = len(files) == 12
    if not ok:
        print(f"FAIL  expected 12 data files, found {len(files)}")
    for f in files:
        try:
            rec = load(f)
            assert rec["placeholder"] == "no" and rec["checksum_ok"] and len(rec["nuclides"]) == 1
            if "components" not in f.parts:
                assert rec["actinide"] is not None
            name, nd = next(iter(rec["nuclides"].items()))
            print(f"PASS  {f.relative_to(data)}: {name}, {len(nd['groups'])} groups, "
                  f"E_rec {nd['energy_rec_J']:.4e} J")
        except (T4FormatError, AssertionError) as e:
            ok = False
            print(f"FAIL  {f}: {e!r}")

    good = (data / "endfb80_U235_thermal.txt").read_text()
    lines = good.split("\n")
    ck = next(i for i, ln in enumerate(lines) if ln.startswith("checksum"))
    gi = next(i for i, ln in enumerate(lines) if ln.startswith("group"))
    g = lines[gi].split()
    ok &= must_fail(good.replace(lines[ck], lines[ck][:-4] + "0000"), "corrupted checksum")
    ok &= must_fail("\n".join(lines[:gi] + [" ".join(g[:2] + ["-" + g[2], g[3]])] + lines[gi + 1:ck]), "negative alpha")
    ok &= must_fail("\n".join(lines[:gi] + [" ".join(g[:3] + ["0"])] + lines[gi + 1:ck]), "lambda = 0")
    ok &= must_fail("\n".join(lines[:gi] + [" ".join(g[:2] + ["1e-3", "1e-9"])] + lines[gi + 1:ck]),
                    "energy check (sum alpha/lambda >= E_rec)")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA))
