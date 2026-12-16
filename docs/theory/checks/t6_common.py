"""Shared helpers for the T6 (junctions and critical flow) verification scripts.

Conventions (docs/theory/T6-junctions-critical-flow.md, T1 contract C1-C8):
  * all polynomial data are Chebyshev series; CGL nodes x_k = cos(pi k/M), k=0..M (x_0=+1);
  * nonlinear terms: values at padded tensor CGL nodes (M_tau, M_xi) -> Chebyshev coefficients
    (DCT-I, here a small dense matrix) -> exact unweighted L2 test integrals (Gram matrices);
  * space-time element residual = Galerkin test of the strong form (T1 C5) with T_b(tau) T_a(xi);
  * every pipe of a network is parametrised away from the node: s=0 at the node, s=L at the far end,
    element 0 touches the node (its xi=-1 face is the junction face).
"""
import numpy as np
from numpy.polynomial import chebyshev as Cb

_fails = []


def check(name, ok, info=""):
    print(("PASS" if ok else "FAIL") + "  " + name + ("  [" + info + "]" if info else ""))
    if not ok:
        _fails.append(name)
    return bool(ok)


def finish():
    if _fails:
        print("\nFAILED: %d check(s): %s" % (len(_fails), ", ".join(_fails)))
        raise SystemExit(1)
    print("\nall checks passed")


# ----------------------------------------------------------------------------- Chebyshev algebra
def cgl(M):
    return np.cos(np.pi * np.arange(M + 1) / M)


def int_T(n):
    """int_{-1}^{1} T_n = 2/(1-n^2) for even n, 0 for odd n."""
    n = np.asarray(n)
    return np.where(n % 2 == 0, 2.0 / (1.0 - n.astype(float) ** 2 + (n % 2)), 0.0)


def gram(N, M):
    """G[a,m] = int T_a T_m dxi (exact), a<=N, m<=M."""
    a = np.arange(N + 1)[:, None]
    m = np.arange(M + 1)[None, :]
    return 0.5 * (int_T(a + m) + int_T(np.abs(a - m)))


def vander(N, x):
    return Cb.chebvander(np.atleast_1d(x), N)


def diffmat(M):
    """Coefficient-space derivative: c -> coefficients of p' (padded to M+1)."""
    D = np.zeros((M + 1, M + 1))
    for j in range(M + 1):
        c = np.zeros(M + 1)
        c[j] = 1
        d = Cb.chebder(c)
        D[:len(d), j] = d
    return D


class Ops:
    """Operators of one space-time element: degree N in xi, Nt in tau, padding Mx, Mt."""

    def __init__(s, N, Nt, Mx=None, Mt=None):
        s.N, s.Nt = N, Nt
        s.Mx = Mx if Mx is not None else 2 * N + 1
        s.Mt = Mt if Mt is not None else 2 * Nt + 1
        s.xx, s.tt = cgl(s.Mx), cgl(s.Mt)
        s.Ex, s.Et = vander(N, s.xx), vander(Nt, s.tt)                    # coefficients -> padded nodal values
        Cx, Ct = np.linalg.inv(vander(s.Mx, s.xx)), np.linalg.inv(vander(s.Mt, s.tt))  # nodal -> coefficients
        s.Px = gram(N, s.Mx) @ Cx                                         # nodal values -> int T_a (.) dxi
        s.PxD = gram(N, s.Mx) @ diffmat(s.Mx) @ Cx                        # nodal values -> int T_a d/dxi(.)
        s.Pt = gram(Nt, s.Mt) @ Ct
        s.Gx, s.Gt = gram(N, N), gram(Nt, Nt)
        s.GtD = s.Gt @ diffmat(Nt)
        s.sx, s.st = (-1.0) ** np.arange(N + 1), (-1.0) ** np.arange(Nt + 1)  # T_a(-1), T_b(-1)
        s.wx, s.wt = int_T(np.arange(N + 1)), int_T(np.arange(Nt + 1))
        s.Wt = int_T(np.arange(s.Mt + 1)) @ Ct                            # Clenshaw-Curtis weights in tau
        s.L2x = np.linalg.solve(s.Gx, s.Px)                               # Pi_N I_M (nodal -> coefficients)
        s.L2t = np.linalg.solve(s.Gt, s.Pt)


def pipe_residual(U, Uprev, Fstar, ops, model, dt, ds, par, far="wall"):
    """Space-time residual of one pipe.
    U [K,m,Nt+1,N+1] Chebyshev coefficients; Uprev [K,m,N+1] previous slab trace at tau=+1;
    Fstar [m,Mt+1]: junction flux f(q*) at the tau nodes (flux INTO the pipe at s=0);
    returns (R with the shape of U, wall flux [m,Mt+1])."""
    o = ops
    nu = dt / ds
    u = np.einsum("tb,kcba,xa->kctx", o.Et, U, o.Ex, optimize=True)
    F = model.flux(u, par)
    S = model.source(u, par)
    R = np.einsum("bm,kcma,na->kcbn", o.GtD, U, o.Gx, optimize=True)
    jump = np.einsum("b,kcba->kca", o.st, U) - Uprev
    R += np.einsum("b,kca,na->kcbn", o.st, jump, o.Gx, optimize=True)
    R += nu * np.einsum("bt,kctx,ax->kcba", o.Pt, F, o.PxD, optimize=True)
    R -= 0.5 * dt * np.einsum("bt,kctx,ax->kcba", o.Pt, S, o.Px, optimize=True)
    qr, ql = u[..., 0], u[..., -1]                 # traces at xi=+1 / xi=-1, shape [K,m,Mt+1]
    fr, fl = F[..., 0], F[..., -1]
    K = U.shape[0]
    Dm = np.zeros_like(qr)                         # D^- at the right face of each element
    Dp = np.zeros_like(qr)                         # D^+ at the left face of each element
    if K > 1:
        Fh = model.numflux(qr[:-1].swapaxes(0, 1), ql[1:].swapaxes(0, 1), par).swapaxes(0, 1)
        Dm[:-1] = Fh - fr[:-1]
        Dp[1:] = fl[1:] - Fh
    Dp[0] = fl[0] - Fstar
    if far == "wall":
        Fw = model.numflux(qr[-1], model.mirror(qr[-1]), par)
    else:
        Fw = fr[-1]
    Dm[-1] = Fw - fr[-1]
    R += nu * np.einsum("bt,kct->kcb", o.Pt, Dm)[..., None]
    R += nu * np.einsum("bt,kct->kcb", o.Pt, Dp)[..., None] * o.sx
    return R, Fw


def pipe_total(U, ops, ds):
    """int over the pipe of q at tau=+1 (per unit area)."""
    end = U.sum(axis=2)                            # T_b(+1)=1
    return 0.5 * ds * np.einsum("kca,a->c", end, ops.wx)


def project(fun, K, ds, ops):
    """Pi_N I_M of fun(s) per element; returns [K,m,N+1]."""
    out = []
    for k in range(K):
        s = ds * (k + 0.5 * (1 + ops.xx))
        out.append(np.einsum("ax,cx->ca", ops.L2x, fun(s)))
    return np.array(out)


def newton(fun, x, tol=1e-12, maxit=30, verbose=False):
    """Newton with a dense forward-difference Jacobian (toy sizes only)."""
    hist = []
    for it in range(maxit):
        r = fun(x)
        nr = np.max(np.abs(r))
        hist.append(nr)
        if verbose:
            print("   newton %d  |R|=%.3e" % (it, nr))
        if nr < tol:
            return x, hist
        J = fd_jacobian(fun, x, r)
        if not (np.all(np.isfinite(J)) and np.all(np.isfinite(r))):
            return x, hist + [np.inf]
        try:
            x = x - np.linalg.solve(J, r)
        except np.linalg.LinAlgError:
            return x, hist + [np.inf]
    r = fun(x)
    hist.append(np.max(np.abs(r)))
    return x, hist


def fd_jacobian(fun, x, r=None):
    r = fun(x) if r is None else r
    J = np.empty((r.size, x.size))
    for j in range(x.size):
        h = 1e-7 * max(1.0, abs(x[j]))
        xp = x.copy()
        xp[j] += h
        J[:, j] = (fun(xp) - r) / h
    return J


# ----------------------------------------------------------------------------- models
class Euler:
    """Ideal gas, q=(rho, rho u, rho E), per unit area (constant area in each pipe); gas constant R=1, c_v=1/(gamma-1)."""
    m = 3

    def __init__(s, gamma=1.4):
        s.g = gamma

    def flux(s, u, par):
        rho, mom, E = u[:, 0], u[:, 1], u[:, 2]
        v = mom / rho
        p = (s.g - 1) * (E - 0.5 * mom * v)
        return np.stack([mom, mom * v + p, v * (E + p)], axis=1)

    def flux1(s, q):
        """q [3,...] -> f [3,...]"""
        v = q[1] / q[0]
        p = (s.g - 1) * (q[2] - 0.5 * q[1] * v)
        return np.stack([q[1], q[1] * v + p, v * (q[2] + p)])

    def source(s, u, par):
        gs = par.get("gs", 0.0)
        z = np.zeros_like(u)
        z[:, 1] = u[:, 0] * gs
        z[:, 2] = u[:, 1] * gs
        return z

    def numflux(s, qL, qR, par):
        """Rusanov; qL,qR [3,...]."""
        fL, fR = s.flux1(qL), s.flux1(qR)
        sm = np.maximum(s.speed(qL), s.speed(qR))
        return 0.5 * (fL + fR) - 0.5 * sm * (qR - qL)

    def speed(s, q):
        v = q[1] / q[0]
        p = (s.g - 1) * (q[2] - 0.5 * q[1] * v)
        return np.abs(v) + np.sqrt(s.g * p / q[0])

    def mirror(s, q):
        return np.stack([q[0], -q[1], q[2]])

    # primitive helpers, w=(rho,u,p)
    def cons(s, w):
        return np.stack([w[0], w[0] * w[1], w[2] / (s.g - 1) + 0.5 * w[0] * w[1] ** 2])

    def primitive(s, q):
        v = q[1] / q[0]
        return np.stack([q[0], v, (s.g - 1) * (q[2] - 0.5 * q[1] * v)])

    def entropy(s, rho, p):
        return np.log(p / rho ** s.g) / (s.g - 1)

    def h(s, rho, p):
        return s.g / (s.g - 1) * p / rho

    def T(s, rho, p):
        return p / rho

    def p0(s, w):
        """stagnation pressure"""
        hh = s.h(w[0], w[2])
        return w[2] * (1 + 0.5 * w[1] ** 2 / hh) ** (s.g / (s.g - 1))

    def s_of_hp(s, h, p):
        rho = s.g / (s.g - 1) * p / h
        return s.entropy(rho, p)


# ----------------------------------------------------------------------------- Euler junction conditions
def star_state(eu, us, ps, wpipe, HJ):
    """Star states from (u*, p*): the thermodynamic state is taken upwind along the u-characteristic,
    u* <= 0 (flow towards the node): entropy of the pipe trace;  u* > 0: total enthalpy H_J of the node.
    No switching parameter: the mass, momentum and energy fluxes are continuous in u* at u*=0."""
    rho, p = wpipe[..., 0], wpipe[..., 2]
    rin = rho * (ps / p) ** (1 / eu.g)
    rout = eu.g / (eu.g - 1) * ps / (HJ - 0.5 * us ** 2)
    return np.stack([np.where(us > 0, rout, rin), us, ps], axis=-1)


def junction_equations(eu, us, ps, wpipe, pJ, HJ, A, Kloss=None, node=False, mode="p0"):
    """Pointwise junction conditions (Def. 3.1 of the chapter) for single-phase Euler.
    us, ps [P]: star velocity (u>0 = from the node into the pipe) and pressure; wpipe [P,3] = (rho,u,p) traces.
    Per pipe:   (C) outgoing acoustic characteristic  p*-p = rho c (u*-u)   (pipe-trace coefficients)
                (M) stagnation pressure               p0(w*) = pJ - K rho* u*|u*|/2
    Direct junction (node=False): unknowns us, ps (2P), pJ, HJ; two more rows: mass and energy balance.
    Volume node (node=True): pJ, HJ are the node pressure and specific enthalpy; 2P rows.
    mode 'H' (negative control, Remark 3.6): (M) replaced by 'equal total enthalpy' H* = pJ for all pipes, with the
    outgoing entropy sbar = HJ and the entropy-flux balance as last row."""
    P = len(A)
    Kloss = np.zeros(P) if Kloss is None else Kloss
    rho, u, p = wpipe[:, 0], wpipe[:, 1], wpipe[:, 2]
    c = np.sqrt(eu.g * p / rho)
    rC = (ps - p) - rho * c * (us - u)
    if mode == "p0":
        ws = star_state(eu, us, ps, wpipe, HJ)
        rs = ws[:, 0]
        Hs = eu.h(rs, ps) + 0.5 * us ** 2
        rM = eu.p0(ws.T) - pJ + Kloss * 0.5 * rs * us * np.abs(us)
        mdot = A * rs * us
        last = [np.sum(mdot), np.sum(mdot * Hs)]
    else:
        rin = rho * (ps / p) ** (1 / eu.g)
        rout = (ps / np.exp((eu.g - 1) * HJ)) ** (1 / eu.g)
        rs = np.where(us > 0, rout, rin)
        Hs = eu.h(rs, ps) + 0.5 * us ** 2
        rM = Hs - pJ
        mdot = A * rs * us
        last = [np.sum(mdot), np.sum(mdot * eu.entropy(rs, ps))]
    if node:
        return np.concatenate([rC, rM])
    return np.concatenate([rC, rM, last])


def solve_junction(eu, wpipe, A, Kloss=None, mode="p0", tol=1e-13):
    """Local junction 'Riemann solver': star states, p_J and H_J (mixing-cup value) from the pipe traces."""
    P = len(A)
    H = eu.h(wpipe[:, 0], wpipe[:, 2]) + 0.5 * wpipe[:, 1] ** 2
    x = np.concatenate([wpipe[:, 1], wpipe[:, 2], [np.mean(eu.p0(wpipe.T)), np.mean(H)]])
    if mode != "p0":
        x[-2:] = np.mean(H), np.mean(eu.entropy(wpipe[:, 0], wpipe[:, 2]))

    def f(x):
        return junction_equations(eu, x[:P], x[P:2 * P], wpipe, x[-2], x[-1], A, Kloss, mode=mode)
    x, hist = newton(f, x, tol=tol, maxit=60)
    ws = star_state(eu, x[:P], x[P:2 * P], wpipe, x[-1]) if mode == "p0" else None
    return ws, x[-2], x[-1], hist[-1]
