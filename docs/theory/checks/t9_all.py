"""Run all T9 checks (docs/theory/T9-closures.md, section 9).  t9_channel and t9_sg_budget take a few minutes."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["t9_correlations.py", "t9_entropy.py", "t9_smoothness.py", "t9_channel.py", "t9_sg_budget.py"]


def main():
    failed = []
    for s in SCRIPTS:
        r = subprocess.run([sys.executable, os.path.join(HERE, s)])
        if r.returncode != 0:
            failed.append(s)
    print("T9 checks: %d/%d scripts passed" % (len(SCRIPTS) - len(failed), len(SCRIPTS)) + ("; FAILED: " + ", ".join(failed) if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
