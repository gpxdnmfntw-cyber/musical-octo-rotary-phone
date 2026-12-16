"""Run all T2 check scripts; exit nonzero if any fails."""
import pathlib
import subprocess
import sys

here = pathlib.Path(__file__).resolve().parent
scripts = ["t2_entropy.py", "t2_eigen.py", "t2_wellbalanced.py", "t2_relaxation.py", "t2_subchar.py", "t2_paths.py",
           "t2_traceliquid.py", "t2_scheme.py", "t2_dalton.py"]
failed = []
for s in scripts:
    r = subprocess.run([sys.executable, str(here / s)], cwd=here, capture_output=True, text=True)
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
    print(f"{'PASS' if r.returncode == 0 else 'FAIL'} {s}: {last}")
    if r.returncode != 0:
        failed.append(s)
        print(r.stdout[-3000:], r.stderr[-3000:])
sys.exit(1 if failed else 0)
