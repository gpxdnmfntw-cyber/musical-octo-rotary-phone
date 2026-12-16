"""Run all T7 check scripts; exit non-zero if any fails."""
import subprocess
import sys
import pathlib

here = pathlib.Path(__file__).parent
scripts = ["t7_tangent.py", "t7_rank_line.py", "t7_ltau.py", "t7_pmg.py", "t7_precond_scalar.py",
           "t7_precond_euler.py", "t7_relaxation.py", "t7_lowmach_nonsmooth.py", "t7_escalation.py"]
bad = []
for s in scripts:
    r = subprocess.run([sys.executable, str(here / s)], capture_output=True, text=True)
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-200:]
    print(f"{s:28s} {'OK  ' if r.returncode == 0 else 'FAIL'} {last}")
    if r.returncode:
        bad.append(s)
sys.exit(1 if bad else 0)
