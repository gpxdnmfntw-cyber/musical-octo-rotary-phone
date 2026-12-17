#!/usr/bin/env python3
"""README sync check: README.md must mention every module, document and build option.

Checks existence only (literal substring), no thresholds or heuristics. Required mentions:
  include/stdg/<module>/ and include/stdg/*.hpp, src/<module>/, benchmarks/<subdir>/,
  app/<name>/, docs/*.md, docs/<subdir>/, docs/gates/L*.md, and each CMake option(STDG_...) in
  CMakeLists.txt and cmake/*.cmake.
Usage: python3 tools/ci/check_readme_sync.py [repo_root]
Exit status 1, one line per missing item, if anything is not mentioned.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

# Items that must not be listed in README.md. Entry: required string -> reason. Keep empty if possible.
ALLOW = {}


def dirs(rel):
    base = ROOT / rel
    return sorted(p.name for p in base.iterdir() if p.is_dir()) if base.is_dir() else []


def files(rel, pattern):
    base = ROOT / rel
    return sorted(p.name for p in base.glob(pattern) if p.is_file()) if base.is_dir() else []


required = []
required += [f"include/stdg/{d}/" for d in dirs("include/stdg")]
required += [f"include/stdg/{f}" for f in files("include/stdg", "*.hpp")]
required += [f"src/{d}/" for d in dirs("src")]
required += [f"benchmarks/{d}/" for d in dirs("benchmarks")]
required += [f"app/{d}/" for d in dirs("app")]
required += [f"docs/{f}" for f in files("docs", "*.md")]
required += [f"docs/{d}/" for d in dirs("docs")]
required += [f"docs/gates/{f}" for f in files("docs/gates", "L*.md")]

cmake_files = [ROOT / "CMakeLists.txt"] + sorted((ROOT / "cmake").glob("*.cmake"))
for cf in cmake_files:
    if cf.is_file():
        text = cf.read_text(encoding="utf-8", errors="replace")
        required += sorted(set(re.findall(r"^\s*option\(\s*(STDG_\w+)", text, re.MULTILINE | re.IGNORECASE)))

readme = (ROOT / "README.md").read_text(encoding="utf-8")
missing = [r for r in required if r not in readme and r not in ALLOW]
for r in missing:
    print(f"README.md does not mention: {r}")
sys.exit(1 if missing else 0)
