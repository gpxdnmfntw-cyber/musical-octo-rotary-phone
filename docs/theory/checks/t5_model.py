"""Linear-coefficient multi-layer radial DG model + space-time (time-DG) slab integrator.

Layers: dict(r0, r1, nel, N, k, rhoc, q (callable q(r,t) or None)); layer with r0==0 starts with the
even-parity (s=r^2) axis element.  Between consecutive layers: ('gap', H) with H = per-radian conductance
(Phi = -H [T], H = r_g h_g or k_g/ln(r_ci/r_f)) or ('sip', None) perfect contact (continuous T enforced weakly).
Outer / inner surfaces: Robin  q'' = h (T - T_f(t)), h = 0 adiabatic.
"""
import numpy as np
from numpy.polynomial import legendre as Lg, chebyshev as Cb
from t5_common import *


class Model:
    def __init__(self, layers, joints, h_out=0.0, Tf_out=lambda t: 0.0, h_in=0.0, Tf_in=lambda t: 0.0, sigma_fac=1.0):
        self.layers, self.h_out, self.Tf_out, self.h_in, self.Tf_in = layers, h_out, Tf_out, h_in, Tf_in
        elems, faces, self.meta = [], [], []
        for li, L in enumerate(layers):
            edges = np.linspace(L["r0"], L["r1"], L["nel"] + 1)
            for ie in range(L["nel"]):
                ra, rb = edges[ie], edges[ie + 1]
                if ra == 0.0:
                    e = dict(N=L["N"], xa=0.0, xb=rb ** 2, C=(lambda x, L=L: 0.5 * L["rhoc"] + 0 * x),
                             a=(lambda x, L=L: 2 * L["k"] * x), form="s", layer=li)
                else:
                    e = dict(N=L["N"], xa=ra, xb=rb, C=(lambda x, L=L: L["rhoc"] * x),
                             a=(lambda x, L=L: L["k"] * x), form="r", layer=li)
                if elems:
                    pl, pe = (li - 1, None)
                    if ie == 0:
                        j = joints[li - 1]
                        faces.append(dict(kind=j[0], H=j[1]))
                    else:
                        faces.append(dict(kind="sip", H=None))
                elems.append(e)
        self.elems = elems
        self.chain = Chain(elems, faces, sigma_fac)
        self.M, self.K = self.chain.assemble()
        self.n = self.chain.n
        self.Rout = layers[-1]["r1"]
        self.Rin = layers[0]["r0"]
        # Robin contributions
        vR, _ = trace(elems[-1]["N"], +1)
        self.gout = np.zeros(self.n)
        self.gout[self.chain.off[-2]:] = vR
        self.K = self.K + self.Rout * h_out * np.outer(self.gout, self.gout)
        self.gin = np.zeros(self.n)
        if self.Rin > 0 and h_in > 0:
            vL, _ = trace(elems[0]["N"], -1)
            self.gin[:elems[0]["N"] + 1] = vL
            self.K = self.K + self.Rin * h_in * np.outer(self.gin, self.gin)

    def load(self, t):
        b = np.zeros(self.n)
        for i, e in enumerate(self.elems):
            L = self.layers[e["layer"]]
            if L.get("q") is None:
                continue
            N = e["N"]
            xg, wg = Lg.leggauss(2 * N + 12)
            h = 0.5 * (e["xb"] - e["xa"])
            x = 0.5 * (e["xa"] + e["xb"]) + h * xg
            V = Cb.chebvander(xg, N)
            if e["form"] == "s":
                r = np.sqrt(x)
                f = 0.5 * L["q"](r, t)
            else:
                f = x * L["q"](x, t)
            b[self.chain.off[i]:self.chain.off[i + 1]] += h * (V.T @ (wg * f))
        b += self.Rout * self.h_out * self.Tf_out(t) * self.gout
        if self.Rin > 0 and self.h_in > 0:
            b += self.Rin * self.h_in * self.Tf_in(t) * self.gin
        return b

    def project(self, fun):
        """Weighted L2 (mass-matrix) projection of T0(r) onto the DG space."""
        b = np.zeros(self.n)
        for i, e in enumerate(self.elems):
            N = e["N"]
            xg, wg = Lg.leggauss(2 * N + 16)
            h = 0.5 * (e["xb"] - e["xa"])
            x = 0.5 * (e["xa"] + e["xb"]) + h * xg
            V = Cb.chebvander(xg, N)
            r = np.sqrt(x) if e["form"] == "s" else x
            Ce = e["C"](x)
            b[self.chain.off[i]:self.chain.off[i + 1]] += h * (V.T @ (wg * Ce * fun(r)))
        # element-wise (block diagonal) solve using element mass only
        c = np.zeros(self.n)
        for i, e in enumerate(self.elems):
            s = slice(self.chain.off[i], self.chain.off[i + 1])
            Me, _ = elem_mats(e["N"], e["xa"], e["xb"], e["C"], e["a"])
            c[s] = np.linalg.solve(Me, b[s])
        return c

    def evaluate(self, c, rpts):
        out = np.zeros(len(rpts))
        for m, r in enumerate(rpts):
            for i, e in enumerate(self.elems):
                ra = np.sqrt(e["xa"]) if e["form"] == "s" else e["xa"]
                rb = np.sqrt(e["xb"]) if e["form"] == "s" else e["xb"]
                if ra - 1e-14 <= r <= rb + 1e-14:
                    x = r * r if e["form"] == "s" else r
                    xi = (2 * x - e["xa"] - e["xb"]) / (e["xb"] - e["xa"])
                    out[m] = Cb.chebval(xi, c[self.chain.off[i]:self.chain.off[i + 1]])
                    break
            else:
                out[m] = np.nan
        return out

    def enthalpy_total(self, c):
        """int r rho c T dr * 1 (linear rho c): 1^T M c  restricted by the T_0.. weights = M applied to unit function."""
        ones = np.zeros(self.n)
        for i, e in enumerate(self.elems):
            ones[self.chain.off[i]] = 1.0
        return ones @ (self.M @ c)


# ---------------- time DG (upwind), Chebyshev in time -----------------
def time_mats(Nt):
    xg, wg = Lg.leggauss(2 * Nt + 4)
    V = Cb.chebvander(xg, Nt)
    D = np.zeros_like(V)
    for j in range(1, Nt + 1):
        e = np.zeros(Nt + 1); e[j] = 1
        D[:, j] = Cb.chebval(xg, Cb.chebder(e))
    Mt = (V.T * wg) @ V
    v0 = Cb.chebvander(np.array([-1.0]), Nt)[0]
    At = (V.T * wg) @ D + np.outer(v0, v0)
    return Mt, At, v0, xg, wg, V


def slab_step(model, u, t0, dt, Nt):
    """One upwind-time-DG slab for M u' + K u = b(t). Returns end value u(t0+dt) and slab coefficients W."""
    Mt, At, v0, xg, wg, V = time_mats(Nt)
    n = model.n
    A = np.kron(At, model.M) + 0.5 * dt * np.kron(Mt, model.K)
    rhs = np.kron(v0, model.M @ u)
    tq = t0 + 0.5 * dt * (xg + 1)
    B = np.array([model.load(t) for t in tq])  # (nq, n)
    for a in range(Nt + 1):
        rhs[a * n:(a + 1) * n] += 0.5 * dt * (V[:, a] * wg) @ B
    W = np.linalg.solve(A, rhs).reshape(Nt + 1, n)
    return W.sum(0), W


# ---------------- nonlinear (temperature-dependent k) spatial residual ----------------
def spatial_residual(model, c, kfun, collocate=True, kc_list=None, gap_H=None):
    """K-part of the residual  R_a = sum_e int a(T) T_x T_a' dx - face terms + Robin  (without load).
    kfun: list (per layer) of callables k(T).  Faces: SIP with penalty from model.chain (built with k_ref),
    gap: H [u][v].  Symmetrization uses a evaluated from the trace of each side (consistent, nonsymmetric Jacobian)."""
    ch = model.chain
    R = np.zeros(model.n)
    traces = []
    for i, e in enumerate(model.elems):
        N = e["N"]
        s = slice(ch.off[i], ch.off[i + 1])
        ce = c[s]
        h = 0.5 * (e["xb"] - e["xa"])
        xg, wg = Lg.leggauss(3 * N + 10)
        x = 0.5 * (e["xa"] + e["xb"]) + h * xg
        V, D = cheb_vals(N, xg)
        kf = kfun[e["layer"]]
        if kc_list is not None:
            kc = kc_list[i]
            kq = Cb.chebval(xg, kc)
        elif collocate:
            xn = cgl(N)
            kc = Cb.chebfit(xn, kf(Cb.chebval(xn, ce)), N)
            kq = Cb.chebval(xg, kc)
        else:
            kq = kf(V @ ce)
        geo = 2 * x if e["form"] == "s" else x
        a = geo * kq
        R[s] += D.T @ (wg * a * (D @ ce)) / h
        # traces for faces
        tr = {}
        for side in (-1, +1):
            v, d = trace(N, side)
            xf = e["xb"] if side > 0 else e["xa"]
            T_f = v @ ce
            geo_f = 2 * xf if e["form"] == "s" else xf
            k_f = Cb.chebval(float(side), kc) if (kc_list is not None or collocate) else kf(T_f)
            tr[side] = (v, d / h, geo_f * k_f, T_f, xf)
        traces.append(tr)
    for i, f in enumerate(ch.faces):
        sL = slice(ch.off[i], ch.off[i + 1])
        sR = slice(ch.off[i + 1], ch.off[i + 2])
        vL, dL, aL, TL, _ = traces[i][+1]
        vR, dR, aR, TR, _ = traces[i + 1][-1]
        jump = vL @ c[sL] - vR @ c[sR]
        if f["kind"] == "gap":
            Hv = gap_H[i] if gap_H is not None else (f["H"](vL @ c[sL], vR @ c[sR]) if callable(f["H"]) else f["H"])
            R[sL] += Hv * jump * vL
            R[sR] -= Hv * jump * vR
        else:
            PhiL = aL * (dL @ c[sL])
            PhiR = aR * (dR @ c[sR])
            avg = 0.5 * (PhiL + PhiR)
            sig = ch.sf * (ch.mu(ch.elems[i], +1) + ch.mu(ch.elems[i + 1], -1))
            # -{Phi}[v]
            R[sL] += -avg * vL
            R[sR] += avg * vR
            # -{a v'}[u]
            R[sL] += -0.5 * aL * dL * jump
            R[sR] += -0.5 * aR * dR * jump
            R[sL] += sig * jump * vL
            R[sR] -= sig * jump * vR
    # Robin surfaces
    sl = slice(ch.off[-2], ch.off[-1])
    R[sl] += model.Rout * model.h_out * (model.gout[sl] @ c[sl]) * model.gout[sl]
    return R


# ---------------- positivity safeguard for the interpolated conductivity (B3) ----------------
def cheb_minmax(kc):
    """Exact min/max of the polynomial sum_j kc_j T_j on [-1,1] (endpoints + real critical points)."""
    pts = [-1.0, 1.0]
    if len(kc) > 2:
        r = Cb.chebroots(Cb.chebder(kc))
        pts += [x.real for x in r if abs(x.imag) < 1e-10 and -1 <= x.real <= 1]
    v = Cb.chebval(np.array(pts), kc)
    return v.min(), v.max()


def damp_k(kc, k_nodal_min, kappa=0.5):
    """Positivity safeguard for the interpolated conductivity k_h = sum kc_j T_j.
    1. If min k_h >= kappa*k_nodal_min  ->  keep k_h (s=1).
    2. Else damp the higher modes, kc_s = [kc_0, s kc_1, ..., s kc_N], with the largest s (bisection, invariant:
       lo admissible, hi not) such that min k_s >= kappa*k_nodal_min.  kc_0 is a positive-weight (Lobatto trapezoid)
       average of the nodal values, so kc_0 >= k_nodal_min and s=0 is always admissible.
    Returns (kc_s, s, k_lo, k_hi) with k_lo, k_hi the exact min / max of k_s on the element (used in mu)."""
    lo_ok = kappa * k_nodal_min
    m, M_ = cheb_minmax(kc)
    if m >= lo_ok:
        return kc.copy(), 1.0, m, M_
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        t = kc.copy(); t[1:] *= mid
        if cheb_minmax(t)[0] >= lo_ok:
            lo = mid
        else:
            hi = mid
    out = kc.copy(); out[1:] *= lo
    m, M_ = cheb_minmax(out)
    return out, lo, m, M_
