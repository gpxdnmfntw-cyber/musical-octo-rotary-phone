"""Run all T5 verification scripts; exit nonzero if any fails."""
import subprocess, sys, os, time
here = os.path.dirname(os.path.abspath(__file__))
scripts = ["t5_lifting.py", "t5_axis.py", "t5_steady.py", "t5_transient.py", "t5_stability.py", "t5_coupling.py", "t5_source.py", "t5_kbound.py", "t5_jacobian.py"]
bad = []
for s in scripts:
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(here, s)], cwd=here, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": here})
    n_pass = r.stdout.count("PASS")
    print("%-18s exit=%d  PASS=%d  FAIL=%d  %.1fs" % (s, r.returncode, n_pass, r.stdout.count("FAIL"), time.time() - t))
    if r.returncode:
        bad.append(s)
        print(r.stdout[-2000:], r.stderr[-1000:])
print("ALL T5 CHECKS PASSED" if not bad else "FAILED: " + ", ".join(bad))
sys.exit(1 if bad else 0)
