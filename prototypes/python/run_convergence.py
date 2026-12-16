"""Spatial-refinement convergence tables (L2 error at final time vs h) -> markdown + json.

usage: python run_convergence.py [--out results_convergence.json] [--workers 4]
Meshes per N are chosen so errors stay above round-off.  CFL = amax*dt/dx (nominal; dt = T/ceil(T*amax/(CFL*dx))).
"""
import argparse
import json
import math
from multiprocessing import Pool

import numpy as np

import stdg1d as S

MESHES = {1: (16, 32, 64, 128), 2: (16, 32, 64, 128), 3: (8, 16, 32, 64), 4: (8, 16, 32, 64),
          5: (4, 8, 16, 32), 6: (4, 8, 16, 32)}
CFLS = (0.5, 2.0, 10.0)
PROBLEMS = ("advection", "burgers")


def job(args):
    problem, N, Ne, cfl, pad = args
    r = S.run(problem, N, Ne, cfl, pad=pad, linear="sparse")
    st = r["stats"]
    return dict(problem=problem, N=N, Ne=Ne, cfl=cfl, pad=pad, err=r["err"], nsteps=r["nsteps"], mass_err=r["mass_err"],
                energy_change=r["energy_change"], newton_mean=float(np.mean(st.newton_its)), newton_max=int(max(st.newton_its)),
                failures=st.failures)


def jobs(pads=(None,)):
    out = []
    for pad_mode in pads:
        for problem in PROBLEMS:
            if pad_mode and problem == "advection":
                continue  # linear flux: padding is a no-op
            for cfl in CFLS:
                for N in MESHES:
                    for Ne in MESHES[N]:
                        out.append((problem, N, Ne, cfl, None if not pad_mode else (3 * N) // 2 + 1))
    return out


def markdown(res):
    lines = []
    for pad in (False, True):
        for problem in PROBLEMS:
            for cfl in CFLS:
                rows = [r for r in res if r["problem"] == problem and r["cfl"] == cfl and bool(r["pad"]) == pad]
                if not rows:
                    continue
                title = f"{problem}, CFL {cfl:g}" + (", padded nonlinearity (M = floor(3N/2)+1 Gauss points)" if pad else ", CGL collocation")
                lines += [f"**{title}**", "", "| N | " + " | ".join(f"Ne={n}: err (order)" for n in range(4)).replace("Ne=0","mesh 1").replace("Ne=1","mesh 2").replace("Ne=2","mesh 3").replace("Ne=3","mesh 4") + " | slabs at finest |", "|---|---|---|---|---|---|"]
                for N in MESHES:
                    rr = sorted([r for r in rows if r["N"] == N], key=lambda r: r["Ne"])
                    cells, prev = [], None
                    for r in rr:
                        o = "" if prev is None else f" ({math.log2(prev / r['err']):.2f})"
                        cells.append(f"{r['Ne']}: {r['err']:.2e}{o}")
                        prev = r["err"]
                    lines.append(f"| {N} | " + " | ".join(cells) + f" | {rr[-1]['nsteps']} |")
                lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_convergence.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pad", action="store_true", help="also run Burgers with padded nonlinearity")
    a = ap.parse_args()
    J = jobs((False, True) if a.pad else (False,))
    J.sort(key=lambda j: -(j[1] + 1) ** 2 * j[2])  # long jobs first
    import sys
    import time
    res, t0 = [], time.time()
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(job, J, chunksize=1)):
            res.append(r)
            print(f"[{i+1}/{len(J)} {time.time()-t0:.0f}s] {r['problem']} N={r['N']} Ne={r['Ne']} cfl={r['cfl']} pad={r['pad']} err={r['err']:.2e}",
                  file=sys.stderr, flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
    print(markdown(res))
