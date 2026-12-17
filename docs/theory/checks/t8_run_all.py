"""Run all T8 verification scripts; exit nonzero if any fails."""
import os
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
scripts = ["t8_equivalence.py", "t8_ptc.py", "t8_calibration.py"]
bad = []
for s in scripts:
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(here, s)], cwd=here, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": here, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    print("%-20s exit=%d  PASS=%d  FAIL=%d  %.1fs" % (s, r.returncode, r.stdout.count("[PASS]"), r.stdout.count("[FAIL]"),
                                                      time.time() - t))
    if r.returncode:
        bad.append(s)
        print(r.stdout[-3000:], r.stderr[-1500:])
print("ALL T8 CHECKS PASSED" if not bad else "FAILED: " + ", ".join(bad))
sys.exit(1 if bad else 0)
