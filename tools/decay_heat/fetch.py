"""Fetch the ENDF/B-VIII.0 input files into a scratch directory and verify them.

    python -I fetch.py /tmp/dhdata/endfb80

The primary distributor (NNDC/BNL, www.nndc.bnl.gov/endf-b8.0) may not be reachable from the build environment, so
the files are taken from a pinned commit of a public mirror (Sandia National Laboratories' NJOY2016 regression data
set) and checked against SHA-256 digests. The same digests were found in two further independent mirrors
(see INPUTS[...]['crosscheck']); nothing from these repositories other than the listed ENDF files is used, and no
ENDF file is committed to this repository. The output directory is laid out as

    <out>/ENDF-B-VIII.0_decay/dec-*.endf   <out>/ENDF-B-VIII.0_nfy/nfy-*.endf   <out>/ENDF-B-VIII.0_neutrons/n-*.endf
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MIRROR = {
    "url": "https://github.com/sandialabs/xsec",
    "commit": "aaafe23d5f80a5eefbf49421a8e7ff591676c13a",
    "prefix": "ENDFB-VIII-0",
}

# SHA-256 of each file; for the decay sublibrary, SHA-256 of the sorted lines "<name>  <sha256>\n" of all dec-*.endf.
INPUTS = {
    "ENDF-B-VIII.0_decay": {
        "digest": "3d7e8130f2a6795e022b3ac7e315eff7c682356d2e15849c4f7a6ba80100cff0",
        "files": 3821,
        "crosscheck": "github.com/SterlingButters/MCNP-Tool-Suite@e53e24fc2bd5e703f78bbf1ca7c2ff117c111725 "
                      "bateman/decay: all 3821 files byte-identical",
    },
    "ENDF-B-VIII.0_nfy/nfy-092_U_235.endf": "9e1320293a544fc03f33f804a15a9e3ccc3be026552ee6dbc03b8d3e24615e41",
    "ENDF-B-VIII.0_nfy/nfy-092_U_238.endf": "05598b1c16117a729a3314842a2de574ffb7c992f679f6e1505c1d566164791c",
    "ENDF-B-VIII.0_nfy/nfy-094_Pu_239.endf": "a2713aa6d0283b879040a07fa29d3e99b2d660b619c6d11a2a71aa9d5c5a2605",
    "ENDF-B-VIII.0_nfy/nfy-094_Pu_241.endf": "cc8b16b267a89502989be7bda5b068a480d93a24da16ca95285915910a30e393",
    "ENDF-B-VIII.0_neutrons/n-092_U_235.endf": "199fb786ec888485a83b4de1f6fecfff2de0096479bde282e6e418153b9f3b79",
    "ENDF-B-VIII.0_neutrons/n-092_U_238.endf": "2843e227f5cb23dc3294afe216442f42eecabfd90c2919dbf233b58da3107510",
    "ENDF-B-VIII.0_neutrons/n-094_Pu_239.endf": "eae697df932ab4635d742123fc476b110271f92689083c0133527f429a48e684",
    "ENDF-B-VIII.0_neutrons/n-094_Pu_241.endf": "8fe214040ef887a285e2593c2ca30f5d794bb2474c26baf43bcea645312b5f25",
}
NFY_CROSSCHECK = ("github.com/jlanversin/ONIX@7328dc6acf705827470819a4367ef2a98c642b74 "
                  "onix/data/other_libs/ENDFVIII/original/ENDF-B-VIII.0_nfy: the four nfy files byte-identical")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decay_digest(decay_dir: Path) -> tuple[str, int]:
    files = sorted(decay_dir.glob("dec-*.endf"))
    lines = "".join(f"{p.name}  {sha256(p)}\n" for p in files)
    return hashlib.sha256(lines.encode()).hexdigest(), len(files)


def verify(root: Path) -> list[str]:
    """Return a list of problems (empty if all inputs match)."""
    problems = []
    dig, n = decay_digest(root / "ENDF-B-VIII.0_decay")
    want = INPUTS["ENDF-B-VIII.0_decay"]
    if dig != want["digest"] or n != want["files"]:
        problems.append(f"decay sublibrary digest {dig} ({n} files) != {want['digest']} ({want['files']})")
    for rel, want in INPUTS.items():
        if rel == "ENDF-B-VIII.0_decay":
            continue
        p = root / rel
        if not p.is_file():
            problems.append(f"missing {rel}")
        elif sha256(p) != want:
            problems.append(f"digest mismatch {rel}")
    return problems


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True)


def fetch(out: Path) -> None:
    out = out.resolve()
    if out.exists() and not verify(out):
        print(f"{out}: inputs already present and verified")
        return
    with tempfile.TemporaryDirectory(prefix="dh_mirror_") as tmp:
        repo = Path(tmp) / "mirror"
        repo.mkdir()
        _git("init", "-q", cwd=repo)
        _git("remote", "add", "origin", MIRROR["url"], cwd=repo)
        _git("config", "core.sparseCheckout", "true", cwd=repo)
        pre = MIRROR["prefix"]
        patterns = [f"/{pre}/ENDF-B-VIII.0_decay/dec-*.endf"] + [f"/{pre}/{rel}" for rel in INPUTS if "/" in rel]
        (repo / ".git" / "info" / "sparse-checkout").write_text("\n".join(patterns) + "\n")
        _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", MIRROR["commit"], cwd=repo)
        _git("checkout", "-q", "FETCH_HEAD", cwd=repo)
        out.mkdir(parents=True, exist_ok=True)
        for sub in ("ENDF-B-VIII.0_decay", "ENDF-B-VIII.0_nfy", "ENDF-B-VIII.0_neutrons"):
            (out / sub).mkdir(exist_ok=True)
            for p in (repo / pre / sub).glob("*.endf"):
                shutil.copy2(p, out / sub / p.name)
    problems = verify(out)
    if problems:
        raise SystemExit("input verification failed:\n  " + "\n  ".join(problems))
    print(f"{out}: inputs fetched and verified")


if __name__ == "__main__":
    fetch(Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/dhdata/endfb80"))
