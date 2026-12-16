"""T3 check: patch interfaces and Newton (section 9 of T3).

Model problem: a scalar "equation of state" P(x) = f'(x) obtained from a
potential f that is represented by two Chebyshev patches meeting at x = 1.

 (a) Independent patches switched at the interface: P jumps by eta (the fit
     error of the derivative).  If the root of P(x) = P* falls into the jump,
     Newton cannot reduce the residual below ~eta/2 (it cycles) (R9.1).
 (b) Partition-of-unity blend of the two potentials on the overlap with a C^2
     weight (stored and evaluated as a Chebyshev series, D15): the blended potential is C^2, P is C^1, Newton converges
     quadratically to the unique root (P9.2), and the blend error obeys the
     Leibniz bound of P9.2.
"""
import numpy as np
from numpy.polynomial import chebyshev as C

import t3_common as tc

chk = tc.Check("t3_patch_continuity")

f = lambda x: x * np.log(x) - x + 0.1 * x ** 3          # potential
fd = (f, lambda x: np.log(x) + 0.3 * x ** 2, lambda x: 1 / x + 0.6 * x, lambda x: -1 / x ** 2 + 0.6)


class Patch1:
    def __init__(self, lo, hi, n):
        self.lo, self.hi = lo, hi
        x = tc.cgl(n)
        self.c = tc.interp1(f(self.t(x)), x)

    def t(self, x):
        return 0.5 * (self.lo + self.hi) + 0.5 * (self.hi - self.lo) * x

    def d(self, t, m):
        x = (2 * t - self.lo - self.hi) / (self.hi - self.lo)
        c = C.chebder(self.c, m) if m else self.c
        return C.chebval(x, c) * (2 / (self.hi - self.lo)) ** m


N = 6
A, B = Patch1(0.4, 1.15, N), Patch1(0.85, 2.0, N)
a, b = 0.85, 1.15                                        # overlap


# Quintic smoothstep as a Chebyshev series in tau = 2 u - 1 (D15; exact rational
# coefficients, verified in t3_blend.py): W = 1/2 + (75/128) T1 - (25/256) T3 + (3/256) T5.
W_CHEB = np.array([1 / 2, 75 / 128, 0, -25 / 256, 0, 3 / 256])


def weight(t):
    """C^2 weight: w = 1 for t <= a, 0 for t >= b; returns w, w', w'' (Clenshaw on the Chebyshev series)."""
    tau = np.clip(2 * (t - a) / (b - a) - 1, -1.0, 1.0)
    h = 2.0 / (b - a)
    return (1 - C.chebval(tau, W_CHEB), -C.chebval(tau, C.chebder(W_CHEB)) * h,
            -C.chebval(tau, C.chebder(W_CHEB, 2)) * h * h)


def P_switch(t, m, xs):
    return np.where(t < xs, A.d(t, m), B.d(t, m))


def blend(t, m):
    w, w1, w2 = weight(t)
    da = [A.d(t, k) for k in range(m + 1)]
    db = [B.d(t, k) for k in range(m + 1)]
    df = [x - y for x, y in zip(da, db)]                 # derivatives of f_A - f_B
    if m == 0:
        return db[0] + w * df[0]
    if m == 1:
        return db[1] + w * df[1] + w1 * df[0]
    return db[2] + w * df[2] + 2 * w1 * df[1] + w2 * df[0]


# --- jump of the switched representation --------------------------------------
# P = f' is increasing.  Depending on the sign of the jump eta = P_B - P_A at the
# switch point, a target inside the jump has no root (eta > 0) or two (eta < 0).
xs_grid = np.linspace(a + 0.01, b - 0.01, 281)
etas = B.d(xs_grid, 1) - A.d(xs_grid, 1)
xs_up = float(xs_grid[np.argmax(etas)])
xs_dn = float(xs_grid[np.argmin(etas)])
eta_up, eta_dn = float(etas.max()), float(etas.min())
chk.ok(eta_up > 1e-7 and eta_dn < -1e-7,
       f"independent patches: P = f' jumps at the switch point, eta = {eta_up:+.2e} at x = {xs_up:.3f}, "
       f"{eta_dn:+.2e} at x = {xs_dn:.3f}")


def newton(Pfun, dPfun, x0, target, nit=40):
    x, hist = x0, []
    for _ in range(nit):
        r = float(Pfun(x)) - target
        hist.append(abs(r))
        if abs(r) < 1e-14:
            break
        x = x - r / float(dPfun(x))
    return x, hist


target = 0.5 * float(A.d(xs_up, 1) + B.d(xs_up, 1))
x, hist = newton(lambda t: P_switch(t, 1, xs_up), lambda t: P_switch(t, 2, xs_up), 1.3, target)
chk.ok(min(hist) > 0.3 * eta_up and len(hist) == 40,
       f"R9.1: upward jump, target inside the jump: no root; Newton cycles, min |F| = {min(hist):.2e} "
       f">= 0.3 eta after 40 iterations")
target = 0.5 * float(A.d(xs_dn, 1) + B.d(xs_dn, 1))
xl, hl = newton(lambda t: P_switch(t, 1, xs_dn), lambda t: P_switch(t, 2, xs_dn), xs_dn - 1e-4, target)
xr, hr = newton(lambda t: P_switch(t, 1, xs_dn), lambda t: P_switch(t, 2, xs_dn), xs_dn + 1e-4, target)
chk.ok(hl[-1] < 1e-14 and hr[-1] < 1e-14 and xl < xs_dn < xr and xr - xl > 1e-6,
       f"R9.1: downward jump: two distinct roots ({xr - xl:.2e} apart), the answer depends on the start")
target = float(fd[1](1.0))
x, hist = newton(lambda t: blend(t, 1), lambda t: blend(t, 2), 1.3, target)
chk.ok(hist[-1] < 1e-14 and len(hist) <= 8,
       f"P9.2: Newton on the C^2 blend converges in {len(hist) - 1} iterations (|F| = {hist[-1]:.1e})")
conv = [hist[i + 1] / hist[i] ** 2 for i in range(len(hist) - 2) if hist[i] < 1e-2 and hist[i + 1] > 1e-13]
chk.ok(len(conv) >= 1 and max(conv) < 10.0, "P9.2: convergence is quadratic (|F_{k+1}| / |F_k|^2 bounded)")

# --- blend error bound ---------------------------------------------------------
tt = np.linspace(a, b, 4001)
eA = [np.max(np.abs(A.d(tt, m) - fd[m](tt))) for m in range(3)]
eB = [np.max(np.abs(B.d(tt, m) - fd[m](tt))) for m in range(3)]
w, w1, w2 = weight(tt)
W1, W2 = np.max(np.abs(w1)), np.max(np.abs(w2))
bound = [max(eA[0], eB[0]),
         max(eA[1], eB[1]) + W1 * (eA[0] + eB[0]),
         max(eA[2], eB[2]) + 2 * W1 * (eA[1] + eB[1]) + W2 * (eA[0] + eB[0])]
act = [np.max(np.abs(blend(tt, m) - fd[m](tt))) for m in range(3)]
print("      m   blend error   Leibniz bound   max single-patch error")
for m in range(3):
    print(f"      {m}   {act[m]:10.3e}   {bound[m]:10.3e}      {max(eA[m], eB[m]):10.3e}")
chk.ok(all(act[m] <= bound[m] * (1 + 1e-9) for m in range(3)),
       "P9.2: blend errors of value, first and second derivative obey the Leibniz bound")
chk.ok(abs(W1 * (b - a) - 1.875) < 1e-3 and abs(W2 * (b - a) ** 2 - 5.7735) < 1e-2,
       "quintic smoothstep constants: max|w'| = 1.875/L, max|w''| = 5.774/L^2 (L = overlap width)")
uu = np.linspace(0, 1, 1001)
mono = 10 * uu ** 3 - 15 * uu ** 4 + 6 * uu ** 5
chk.ok(np.max(np.abs(C.chebval(2 * uu - 1, W_CHEB) - mono)) < 1e-14,
       "the Chebyshev series of the weight equals the quintic smoothstep 10u^3 - 15u^4 + 6u^5 (to rounding)")
# continuity of the blend at the ends of the overlap
jmp = max(abs(float(blend(np.array(a + 1e-12), m) - A.d(a, m))) for m in range(3))
jmp = max(jmp, max(abs(float(blend(np.array(b - 1e-12), m) - B.d(b, m))) for m in range(3)))
chk.ok(jmp < 1e-8, f"blend joins the single patches with continuous value, f', f'' (max jump {jmp:.1e})")
chk.finish()
