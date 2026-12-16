"""Run all T6 verification scripts; exit nonzero if any fails."""
import subprocess, sys, os, time
here = os.path.dirname(os.path.abspath(__file__))
scripts = ["t6_junction.py", "t6_areajump.py", "t6_acoustic.py", "t6_network.py", "t6_wellbalanced.py", "t6_sound_speeds.py", "t6_critical_flow.py", "t6_components.py"]
bad = []
tot = 0
for s in scripts:
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(here, s)], cwd=here, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": here, "OMP_NUM_THREADS": "1"})
    n_pass = sum(l.startswith("PASS") for l in r.stdout.splitlines())
    n_fail = sum(l.startswith("FAIL") for l in r.stdout.splitlines())
    tot += n_pass
    print("%-22s exit=%d  PASS=%d  FAIL=%d  %.1fs" % (s, r.returncode, n_pass, n_fail, time.time() - t))
    if r.returncode:
        bad.append(s)
        print(r.stdout[-2000:], r.stderr[-1000:])
print(("ALL T6 CHECKS PASSED (%d)" % tot) if not bad else "FAILED: " + ", ".join(bad))
sys.exit(1 if bad else 0)
