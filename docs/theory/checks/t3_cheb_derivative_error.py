"""T3 check: derivative-error amplification of Chebyshev interpolants.

Verifies, on functions with known Chebyshev coefficients, the bounds of
T3 section 6:

  (P6.2)  || (f - p_N)^(m) ||_inf <= 2 sum_{k>N} |a_k| T_k^(m)(1)      (CGL interpolant)
          || (f - f_N)^(m) ||_inf <=   sum_{k>N} |a_k| T_k^(m)(1)      (truncation)
  (P6.3)  tensor-product version with mixed derivatives
  (P6.4)  noise: nodal perturbations of size delta change the m-th derivative
          of the interpolant by at most Lambda_N T_N^(m)(1) delta (V. Markov +
          Lebesgue), and the Markov factor is attained
  (R6.5)  interior vs edge: derivative errors concentrate at the patch edges
  (R6.6)  patch width trade-off: truncation error falls, noise floor rises
          like (2/Delta)^m when the patch shrinks
"""
import numpy as np
from numpy.polynomial import chebyshev as C

import t3_common as tc

chk = tc.Check("t3_cheb_derivative_error")
xx = np.linspace(-1.0, 1.0, 4001)

# ---------------------------------------------------------------------------
# 1D model: f(x) = 1/(a - x), pole at x = a > 1, Bernstein parameter
# rho = a + sqrt(a^2 - 1); exact coefficients a_k = 2 rho^-k / sqrt(a^2-1) (k >= 1).
# ---------------------------------------------------------------------------
a = 1.25
rho = a + np.sqrt(a * a - 1.0)            # = 2
sq = np.sqrt(a * a - 1.0)


def fder(x, m):
    return float(np.prod(np.arange(1, m + 1))) / (a - x) ** (m + 1)


def coef(k):
    return 2.0 / sq * rho ** (-np.asarray(k, float))


# exact coefficients reproduce f (sanity of the closed form)
K = np.arange(0, 200)
ak = coef(K)
ak[0] = 1.0 / sq
chk.ok(np.max(np.abs(C.chebval(xx, ak) - fder(xx, 0))) < 1e-13,
       "closed-form Chebyshev coefficients of 1/(a-x) reproduce f")

print("    N    m   err(interp)   bound(P6.2)  ratio   err(trunc)  bound      "
      "err/err_0   T_{N+1}^(m)(1)")
ok_interp = ok_trunc = True
tight = []
amp = []
for N in (4, 8, 12, 16, 24, 32):
    x = tc.cgl(N)
    c = tc.interp1(fder(x, 0), x)
    tail = np.arange(N + 1, 400)
    e0 = None
    for m in (0, 1, 2, 3):
        tm = np.array([tc.tm1(int(k), m) for k in tail])
        bound_tr = float(np.sum(coef(tail) * tm))
        err_i = np.max(np.abs(C.chebval(xx, C.chebder(c, m) if m else c) - fder(xx, m)))
        ctr = ak[:N + 1]
        err_t = np.max(np.abs(C.chebval(xx, C.chebder(ctr, m) if m else ctr) - fder(xx, m)))
        floor = 1e-11 * fder(1.0, m)     # rounding floor of the comparison itself
        ok_interp &= err_i <= 2 * bound_tr * (1 + 1e-9) + floor
        ok_trunc &= err_t <= bound_tr * (1 + 1e-9) + floor
        if m == 0:
            e0 = err_i
        if err_i > 100 * floor:
            tight.append(2 * bound_tr / err_i)
            if m:
                amp.append((err_i / e0) / tc.tm1(N + 1, m))
        print(f"   {N:3d}   {m}   {err_i:10.3e}   {2 * bound_tr:10.3e}  {2 * bound_tr / err_i:6.2f}"
              f"   {err_t:10.3e}  {bound_tr:10.3e}  {err_i / e0:10.3e}  {tc.tm1(N + 1, m):10.3e}")
chk.ok(ok_interp, "P6.2: interpolant derivative errors (m = 0..3) below 2 sum |a_k| T_k^(m)(1)")
chk.ok(ok_trunc, "P6.2: truncation derivative errors (m = 0..3) below sum |a_k| T_k^(m)(1)")
chk.ok(max(tight) < 10, f"P6.2 overestimates by at most a factor {max(tight):.2f} < 10 for this f (N <= 32)")
chk.ok(0.1 < min(amp) and max(amp) < 10.0,
       f"amplification err_m/err_0 = Theta(T_(N+1)^(m)(1)) ~ N^(2m): ratio in "
       f"[{min(amp):.2f}, {max(amp):.2f}]")

# closed-form geometric bound of P6.2: S_m <= T_{N+1}^(m)(1) rho^-(N+1) / (1 - q)
okg = True
for N in (4, 8, 16, 32):
    for m in (0, 1, 2, 3):
        tail = np.arange(N + 1, 600)
        S = float(np.sum(rho ** (-tail.astype(float)) * np.array([tc.tm1(int(k), m) for k in tail])))
        q = tc.tm1(N + 2, m) / tc.tm1(N + 1, m) / rho
        if q < 1:
            okg &= S <= tc.tm1(N + 1, m) * rho ** (-(N + 1)) / (1 - q) * (1 + 1e-12)
chk.ok(okg, "geometric closed form S_m(N,rho) <= T_{N+1}^(m)(1) rho^-(N+1)/(1-q_N) (when q_N < 1)")

# ---------------------------------------------------------------------------
# R6.5: interior vs edge
# ---------------------------------------------------------------------------
N = 16
x = tc.cgl(N)
c = tc.interp1(fder(x, 0), x)
xi = xx[np.abs(xx) <= 0.8]
r = []
for m in (1, 2):
    full = np.max(np.abs(C.chebval(xx, C.chebder(c, m)) - fder(xx, m)))
    inner = np.max(np.abs(C.chebval(xi, C.chebder(c, m)) - fder(xi, m)))
    r.append(full / inner)
    print(f"    N=16, m={m}: max abs. error on [-1,1] {full:.2e}, on [-0.8,0.8] {inner:.2e}")
chk.ok(r[0] > 3 and r[1] > 20,
       f"R6.5: derivative errors concentrate at the edges (edge/interior ratio "
       f"{r[0]:.0f} for m=1, {r[1]:.0f} for m=2 at N=16)")

# ---------------------------------------------------------------------------
# P6.4: noise amplification (Markov x Lebesgue) and sharpness of Markov factor
# ---------------------------------------------------------------------------
rng = np.random.default_rng(7)
okn = True
worst_frac = 0.0
for N in (8, 16, 32):
    x = tc.cgl(N)
    lam = tc.lebesgue_bound(N)
    for m in (1, 2):
        for _ in range(200):
            d = rng.uniform(-1, 1, N + 1)
            q = tc.interp1(d, x)
            val = np.max(np.abs(C.chebval(xx, C.chebder(q, m))))
            okn &= val <= lam * tc.tm1(N, m)
            worst_frac = max(worst_frac, val / (lam * tc.tm1(N, m)))
        # adversarial data d_j = (-1)^j  ->  q = +-T_N, attains T_N^(m)(1)
        d = np.cos(np.pi * np.arange(N, -1, -1))
        q = tc.interp1(d, x)
        val = np.max(np.abs(C.chebval(xx, C.chebder(q, m))))
        okn &= abs(val / tc.tm1(N, m) - 1) < 1e-8
chk.ok(okn, "P6.4: noise in m-th derivative <= Lambda_N T_N^(m)(1) delta; alternating "
            f"data attains T_N^(m)(1) delta (random data reach {worst_frac:.2f} of the bound)")

# ---------------------------------------------------------------------------
# P6.3: tensor product, mixed derivatives.  f(x,y) = 1/(a - (x + y)/2) + cos(2xy)
# coefficients from a degree-64 interpolant (resolved to rounding).
# ---------------------------------------------------------------------------
def f2(x, y):
    return 1.0 / (1.6 - 0.5 * (x + y)) + np.cos(2.0 * x * y)


NB = 64
xb = tc.cgl(NB)
A = tc.interp2(f2(xb[:, None], xb[None, :]), xb, xb)
xt = np.linspace(-1, 1, 201)
XT, YT = np.meshgrid(xt, xt, indexing="ij")
ok2 = True
print("    2D:  N   (mx,my)   err         bound(P6.3)")
for N in (6, 10, 14):
    x = tc.cgl(N)
    c = tc.interp2(f2(x[:, None], x[None, :]), x, x)
    for (mx, my) in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
        ref = tc.val2(tc.der2(A, mx, my), XT, YT)
        err = np.max(np.abs(tc.val2(tc.der2(c, mx, my), XT, YT) - ref))
        tx = np.array([tc.tm1(k, mx) for k in range(NB + 1)])
        ty = np.array([tc.tm1(k, my) for k in range(NB + 1)])
        Wt = np.abs(A) * tx[:, None] * ty[None, :]
        Wt[:N + 1, :N + 1] = 0.0
        bound = 2 * Wt.sum()
        ok2 &= err <= bound * (1 + 1e-6) + 1e-9
        print(f"        {N:3d}  ({mx},{my})    {err:10.3e}  {bound:10.3e}")
chk.ok(ok2, "P6.3: tensor interpolant mixed-derivative errors below "
            "2 sum_{(j,k) outside box} |a_jk| T_j^(mx)(1) T_k^(my)(1)")

# ---------------------------------------------------------------------------
# R6.6: patch-width trade-off.  g(t) = log t on [1 - D/2, 1 + D/2], data with
# relative rounding-type noise eps.  Truncation ~ rho(D)^-N, noise floor of the
# second derivative ~ (2/D)^2 Lambda_N T_N''(1) eps |g|.
# ---------------------------------------------------------------------------
eps = 1e-13
N = 12
print("    patch width D, N=12, eps=1e-13: error of g'' (abs), predicted noise bound")
errs = []
okp = True
for D in (1.6, 0.8, 0.4, 0.2, 0.1, 0.05):
    x = tc.cgl(N)
    t = 1.0 + 0.5 * D * x
    gv = 1.0 + np.log(t)
    worst = 0.0
    for _ in range(20):
        noisy = gv * (1 + eps * rng.uniform(-1, 1, N + 1))
        c = tc.interp1(noisy, x)
        tt = 1.0 + 0.5 * D * xx
        d2 = C.chebval(xx, C.chebder(c, 2)) * (2 / D) ** 2
        worst = max(worst, np.max(np.abs(d2 + 1 / tt ** 2)))
    # truncation part: exact data
    c = tc.interp1(gv, x)
    trunc = np.max(np.abs(C.chebval(xx, C.chebder(c, 2)) * (2 / D) ** 2 + 1 / (1.0 + 0.5 * D * xx) ** 2))
    noise_bound = (2 / D) ** 2 * tc.lebesgue_bound(N) * tc.tm1(N, 2) * eps * np.max(np.abs(gv))
    okp &= worst <= trunc + noise_bound + 1e-12
    errs.append(worst)
    print(f"        D={D:5.2f}  err={worst:9.2e}  truncation={trunc:9.2e}  noise bound={noise_bound:9.2e}")
chk.ok(okp, "R6.6: total second-derivative error <= truncation + (2/D)^2 Lambda_N T_N''(1) eps |g|")
imin = int(np.argmin(errs))
chk.ok(0 < imin < len(errs) - 1 and errs[-1] > 10 * errs[imin],
       "R6.6: an optimal patch width exists; shrinking the patch further increases the "
       f"second-derivative error (best D index {imin}, err {errs[imin]:.1e} vs {errs[-1]:.1e} at smallest D)")
chk.finish()
