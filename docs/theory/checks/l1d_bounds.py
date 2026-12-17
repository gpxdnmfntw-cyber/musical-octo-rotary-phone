"""L1-D checks, part 1: Chebyshev range certificates, subcell objects, indicators, limiter.

Run: OMP_NUM_THREADS=1 python3 l1d_bounds.py     (~10 s)
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from l1d_common import (check, finish, cgl, gram, int_T, subcell_edges, avg_matrix, restriction,
                        min_enclosure, range_enclosure, l1_lower, cheb_product_2d,
                        scale_to_bounds, decay_rough, proj)

rng = np.random.default_rng(1)

# ---- restriction is exact
N = 6
c = rng.standard_normal(N + 1)
R = restriction(N, -0.3, 0.45)
y = np.linspace(-1, 1, 7)
check("restriction to a sub-interval is exact",
      np.allclose(C.chebval(y, R @ c), C.chebval(-0.3 + 0.375 * (y + 1), c), atol=1e-13))

# ---- enclosure: rigorous and convergent (1D to round-off, 2D to 1e-8)
worst_gap, worst_viol, worst_boxes = 0.0, 0.0, 0
xs = np.linspace(-1, 1, 4001)
for n in (4, 7, 13):
    for _ in range(20):
        c = rng.standard_normal(n) / (1 + np.arange(n))
        lo, hi, nb = min_enclosure(c, tol=8 * np.finfo(float).eps * np.abs(c).sum() * n)
        bm = C.chebval(xs, c).min()
        worst_gap = max(worst_gap, hi - lo)
        worst_viol = max(worst_viol, lo - bm)
        worst_boxes = max(worst_boxes, nb)
check("1D min enclosure: lo <= min, width at round-off", worst_viol <= 1e-14 and worst_gap <= 1e-12,
      f"width {worst_gap:.1e}, at most {worst_boxes} boxes")
worst_gap, worst_viol, worst_boxes = 0.0, 0.0, 0
g = np.linspace(-1, 1, 201)
for n in (4, 7):
    for _ in range(10):
        c = rng.standard_normal((n, n)) / (1 + np.add.outer(np.arange(n), np.arange(n)))
        lo, hi, nb = min_enclosure(c, tol=1e-8, max_boxes=10 ** 6)
        bm = C.chebgrid2d(g, g, c).min()
        worst_gap = max(worst_gap, hi - lo)
        worst_viol = max(worst_viol, lo - bm)
        worst_boxes = max(worst_boxes, nb)
check("2D min enclosure: lo <= min, width <= 1e-8", worst_viol <= 1e-14 and worst_gap <= 1.1e-8,
      f"width {worst_gap:.1e}, at most {worst_boxes} boxes")

# ---- certificate decides where the one-pass bound fails: p = q^2 + s
q = np.zeros((3, 3)); q[1, 1] = 1.0; q[0, 2] = 0.5
p = cheb_product_2d(q, q)
ok = l1_lower(p) < -0.5
for s in (1e-1, 1e-3):
    ps = p.copy(); ps[0, 0] += s
    lo, hi, nb1 = min_enclosure(ps, threshold=0.0)
    ok &= lo > 0.0
    ps[0, 0] -= 2 * s
    lo, hi, nb2 = min_enclosure(ps, threshold=0.0)
    ok &= hi <= 0.0
check("positivity certificate of q^2 + s (one-pass l1 bound is < -0.5)", ok,
      f"s=1e-3: {nb1} boxes to certify, {nb2} to refute")

# ---- Euler admissibility functional rho*E - m^2/2 as an exact Chebyshev product
N = 4
rho = rng.standard_normal((N + 1, N + 1)) * 0.05; rho[0, 0] = 1.0
m = rng.standard_normal((N + 1, N + 1)) * 0.05
E = rng.standard_normal((N + 1, N + 1)) * 0.05; E[0, 0] = 2.0
pi_ = cheb_product_2d(rho, E) - 0.5 * cheb_product_2d(m, m)
x = np.linspace(-1, 1, 9)
ref = (C.chebgrid2d(x, x, rho) * C.chebgrid2d(x, x, E)
       - 0.5 * C.chebgrid2d(x, x, m) ** 2)
lo, hi, nb = min_enclosure(pi_, threshold=0.0)
check("rho*E - m^2/2 is a degree-2N Chebyshev series; p > 0 certified",
      np.allclose(C.chebgrid2d(x, x, pi_), ref, atol=1e-13) and lo > 0, f"{nb} box(es)")

# ---- subcell objects
ok = True
for N in range(1, 9):
    e = subcell_edges(N)
    A = avg_matrix(N, e)
    h = np.diff(e)
    c = rng.standard_normal(N + 1)
    ok &= abs(h @ (A @ c) - int_T(N) @ c) < 1e-13                    # mean preserved
    ok &= np.linalg.cond(A) < 1e3                                     # invertible, benign
    Ppc = np.linalg.solve(gram(N), (A * h[:, None]).T)
    gv = rng.standard_normal(N + 1)
    ok &= abs(int_T(N) @ (Ppc @ gv) - h @ gv) < 1e-12                 # integral of projection
check("subcell averages on CGL(N+1) subcells: invertible, mean- and integral-preserving, N=1..8", ok,
      "cond(A) = " + ", ".join(f"{np.linalg.cond(avg_matrix(N, subcell_edges(N))):.1f}" for N in range(1, 9)))

# positive subcell averages do NOT imply a positive polynomial (hence the FV encoding rule)
N = 5
A = avg_matrix(N, subcell_edges(N))
w = np.array([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3])
c = np.linalg.solve(A, w)
check("P_N polynomial of positive subcell data can be negative (FV data are read as subcell values)",
      min_enclosure(c, tol=1e-12)[1] < 0, f"min = {min_enclosure(c, tol=1e-12)[1]:.3f}")

# ---- decay test: jumps vs resolved smooth waves (hh = wavelengths per element)
ok = True
jmin, smax = np.inf, 0.0
for N in (3, 4, 5, 6):
    P = proj(N, 64) @ np.linalg.inv(C.chebvander(cgl(64), 64))
    for hh in (0.1, 0.02):
        r, v = decay_rough(P @ np.sin(1.0 + 2 * np.pi * hh * cgl(64) / 2))
        ok &= not r
        smax = max(smax, v)
    for pos in (-0.9, -0.6, 0.0, 0.33, 0.8, 0.95):
        r, v = decay_rough(P @ np.where(cgl(64) > pos, 1.0, 0.0))
        ok &= r
        jmin = min(jmin, v)
    ok &= not decay_rough(np.r_[3.0, 1e-17 * rng.standard_normal(N)])[0]
# an under-resolved smooth wave (one wavelength per element, N = 3) is rough as well: the test
# measures resolution, which is the intended meaning of "troubled"
ok &= decay_rough(proj(3, 64) @ np.linalg.inv(C.chebvander(cgl(64), 64)) @ np.sin(np.pi * cgl(64)))[0]
check("decay test (energy fraction * n^4 >= 1, no tuned constant): jumps rough, resolved waves not, N=3..6",
      ok, f"jumps >= {jmin:.1f}, resolved waves <= {smax:.2f}")

# ---- scaling limiter with certified bounds
N = 5
c = proj(N, 64) @ np.linalg.inv(C.chebvander(cgl(64), 64)) @ np.where(cgl(64) > 0.3, 1.0, 0.01)
mean0 = 0.5 * int_T(N) @ c
cl, th = scale_to_bounds(c, 0.0, 1.0)
lo, _, _, hi = range_enclosure(cl, 1e-13)
check("mean-preserving scaling limiter: certified range, exact mean",
      0 < th < 1 and lo >= -1e-12 and hi <= 1 + 1e-12 and abs(0.5 * int_T(N) @ cl - mean0) < 1e-15,
      f"theta = {th:.3f}, range [{lo:.2e}, {hi:.6f}]")
finish()
