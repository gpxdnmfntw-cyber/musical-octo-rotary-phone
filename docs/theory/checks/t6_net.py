"""Star network of P pipes (single-phase Euler, ideal gas) meeting at one node; space-time Chebyshev DG.

Unknowns of one slab:  pipe coefficients U_i [K,3,Nt+1,N+1];
                       star states w*_i (rho,u,p) at the Mt+1 padded tau-CGL nodes (nodal values of a
                       degree-Mt Chebyshev series in tau);
                       direct junction (V=0): p_J and H_J (mixing-cup total enthalpy) at the tau nodes;
                       volume node (V>0):     Y_J=(rho_J, (rho e)_J), Chebyshev series of degree Nt in tau.
Junction flux into pipe i: f(q*_i) (T6 Def. 4.1); junction conditions collocated at the same tau nodes
at which the face flux is evaluated ('same' ) or, as a negative control, at the Nt+1 unpadded nodes ('coarse').
"""
import numpy as np
from t6_common import Ops, Euler, pipe_residual, pipe_total, project, newton, junction_equations, vander, cgl


class Net:
    def __init__(s, A, L, K, N, Nt, dt, gs=None, V=0.0, Kloss=None, colloc="same", mode="p0", gamma=1.4):
        s.eu = Euler(gamma)
        s.A, s.L, s.K, s.dt, s.V = np.asarray(A, float), np.asarray(L, float), K, dt, V
        s.P = len(A)
        s.ops = Ops(N, Nt)
        s.ds = s.L / K
        s.gs = np.zeros(s.P) if gs is None else np.asarray(gs, float)
        s.Kloss = Kloss
        s.colloc, s.mode = colloc, mode
        o = s.ops
        s.nU = K * 3 * (Nt + 1) * (N + 1)
        if colloc == "same":
            s.nj = o.Mt + 1
            s.Ej = np.eye(o.Mt + 1)                       # star nodal values -> values at flux nodes
            s.Etj = o.Et
        else:                                             # star states: degree Nt, conditions at Nt+1 nodes
            s.nj = Nt + 1
            tc = cgl(Nt)
            s.Ej = vander(Nt, o.tt) @ np.linalg.inv(vander(Nt, tc))
            s.Etj = vander(Nt, tc)
        s.nx = s.P * s.nU + 3 * s.P * s.nj + (2 * s.nj if V == 0 else 2 * (Nt + 1))

    # ------------------------------------------------------------------ packing
    def unpack(s, x):
        o = s.ops
        U = x[:s.P * s.nU].reshape(s.P, s.K, 3, o.Nt + 1, o.N + 1)
        i0 = s.P * s.nU
        W = x[i0:i0 + 3 * s.P * s.nj].reshape(s.P, 3, s.nj)
        rest = x[i0 + 3 * s.P * s.nj:]
        return U, W, rest

    def initial(s, funs, node=None):
        """funs[i](s) -> conservative [3,len(s)]; returns end-of-slab traces [P,K,3,N+1] (+ node state)."""
        return np.array([project(f, s.K, s.ds[i], s.ops) for i, f in enumerate(funs)]), node

    def guess(s, Uend, node):
        o = s.ops
        U = np.zeros((s.P, s.K, 3, o.Nt + 1, o.N + 1))
        U[:, :, :, 0, :] = Uend
        tr = np.einsum("pca,a->pc", Uend[:, 0], o.sx)                 # traces at the node
        w = s.eu.primitive(tr.T).T                                    # [P,3]
        W = np.repeat(w[:, :, None], s.nj, axis=2)
        if s.V == 0:
            H = s.eu.h(w[:, 0], w[:, 2]) + 0.5 * w[:, 1] ** 2
            rest = np.concatenate([np.full(s.nj, np.mean(s.eu.p0(w.T))), np.full(s.nj, np.mean(H))])
        else:
            rest = np.zeros((2, o.Nt + 1))
            rest[:, 0] = node
            rest = rest.ravel()
        return np.concatenate([U.ravel(), W.ravel(), rest])

    # ------------------------------------------------------------------ residual
    def residual(s, x, Uend, node):
        o, eu = s.ops, s.eu
        U, W, rest = s.unpack(x)
        Wf = np.einsum("tj,pcj->pct", s.Ej, W)                        # star states at the flux nodes
        out = []
        tr_nodes = []
        s.Fstar = []
        s.Fwall = []
        for i in range(s.P):
            Fst = eu.flux1(eu.cons(Wf[i]))
            R, Fw = pipe_residual(U[i], Uend[i], Fst, o, eu, s.dt, s.ds[i], {"gs": s.gs[i]})
            out.append(R.ravel())
            s.Fstar.append(Fst)
            s.Fwall.append(Fw)
            tr = np.einsum("tb,cba,a->ct", s.Etj, U[i, 0], o.sx)      # pipe trace at the node, junction nodes
            tr_nodes.append(eu.primitive(tr))
        tr_nodes = np.array(tr_nodes)                                 # [P,3,nj]
        Fst = np.array(s.Fstar)                                       # [P,3,Mt+1]
        if s.V == 0:
            for t in range(s.nj):
                out.append(junction_equations(eu, W[:, :, t], tr_nodes[:, :, t], rest[t], rest[s.nj + t], s.A, s.Kloss, mode=s.mode))
        else:
            Y = rest.reshape(2, o.Nt + 1)
            Yn = Y @ s.Etj.T                                          # node state at junction nodes
            pJ = (eu.g - 1) * Yn[1]
            hJ = eu.g * Yn[1] / Yn[0]
            for t in range(s.nj):
                out.append(junction_equations(eu, W[:, :, t], tr_nodes[:, :, t], pJ[t], hJ[t], s.A, s.Kloss, node=True))
            net = np.einsum("p,pct->ct", s.A, Fst[:, [0, 2], :])       # mass and energy flow out of the node
            Rn = Y @ o.GtD.T + np.outer(Y @ o.st - node, o.st) + 0.5 * s.dt / s.V * net @ o.Pt.T
            out.append(Rn.ravel())
        return np.concatenate(out)

    def step(s, Uend, node, tol=1e-12, verbose=False):
        x0 = s.guess(Uend, node)
        x, hist = newton(lambda x: s.residual(x, Uend, node), x0, tol=tol, verbose=verbose)
        s.residual(x, Uend, node)                                     # refresh Fstar/Fwall at the solution
        U, W, rest = s.unpack(x)
        new_node = rest.reshape(2, -1).sum(axis=1) if s.V > 0 else None
        return U.sum(axis=3), new_node, x, hist

    # ------------------------------------------------------------------ diagnostics
    def totals(s, Uend, node):
        """total mass and energy in pipes (+ node)"""
        tot = np.zeros(3)
        for i in range(s.P):
            tot += s.A[i] * np.einsum("kca,a->c", Uend[i], s.ops.wx) * 0.5 * s.ds[i]
        if s.V > 0:
            tot[0] += s.V * node[0]
            tot[2] += s.V * node[1]
        return tot

    def junction_integrals(s, x):
        """time integrals over the slab of sum_i A_i f(q*_i) (mass, momentum, energy) and of the entropy flux."""
        eu = s.eu
        U, W, rest = s.unpack(x)
        Wf = np.einsum("tj,pcj->pct", s.Ej, W)
        F = np.array(s.Fstar)
        net = 0.5 * s.dt * np.einsum("p,pct,t->c", s.A, F, s.ops.Wt)
        md = s.A[:, None] * Wf[:, 0] * Wf[:, 1]
        sst = eu.entropy(Wf[:, 0], Wf[:, 2])
        if s.V == 0:
            prod = (md * sst).sum(axis=0)                             # net entropy flux into the pipes
        else:                                                         # + V d(rho s)_J/dt by the Gibbs relation
            Yn = rest.reshape(2, -1) @ s.ops.Et.T
            pJ, hJ = (eu.g - 1) * Yn[1], eu.g * Yn[1] / Yn[0]
            TJ = pJ / Yn[0]
            gJ = hJ - TJ * eu.entropy(Yn[0], pJ)
            Hst = eu.h(Wf[:, 0], Wf[:, 2]) + 0.5 * Wf[:, 1] ** 2
            prod = (md * (sst - (Hst - gJ) / TJ)).sum(axis=0)
        return net, prod, Wf
