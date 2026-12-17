"""Run all L1-D check scripts (docs/theory/L1D-robustness.md).  ~10 min in total."""
import subprocess
import sys

fail = 0
for s in ("l1d_bounds.py", "l1d_burgers.py", "l1d_euler.py"):
    print(f"==== {s}", flush=True)
    fail += subprocess.call([sys.executable, s]) != 0
sys.exit(1 if fail else 0)
