"""T6 check (c): a junction at rest with gravity is preserved to round-off.

Three straight pipes with different inclinations (tangential gravity g_s = g.t differs per pipe) and
different temperatures (hot/cold, density differs by pipe and varies along each pipe) meet at one node.
Rest state: u=0, dp/ds = rho g_s, equal pressure at the node. The densities are polynomials of degree
<= N-1 in s, so the hydrostatic pressure (degree <= N) is in the DG space.
 W1  the slab residual of the rest state is at round-off (direct junction and volume node)
 W2  volume node: after several implicit slabs the state is still at rest
 W3  volume node: Newton started from a perturbed guess (velocities of both signs at the node, i.e. across
     the flow-reversal switch of the junction conditions) converges back to the rest state
 W4  negative control: hydrostatic state NOT in the DG space (isothermal exponential atmosphere):
     the residual is small but not round-off and decays spectrally with N (well-balancing by accuracy)
"""
import numpy as np
from t6_common import check, finish, newton
from t6_net import Net

g = 1.4
A = [1.0, 0.6, 0.8]
L = [1.0, 0.8, 1.2]
gs = [-0.5, 0.4, 0.0]                # pipe 1 rises, pipe 2 descends, pipe 3 horizontal (g_s = g . t)
rho0 = [1.0, 0.7, 1.3]              # hot and cold pipes at the same node pressure
slope = [0.3, -0.2, 0.1]
pJ = 1.0


def rest_fun(i, kind="poly"):
    def f(s):
        if kind == "poly":
            rho = rho0[i] * (1 + slope[i] * s)
            p = pJ + gs[i] * rho0[i] * (s + 0.5 * slope[i] * s * s)
        else:                                               # isothermal: p = pJ exp(gs s/RT), RT = pJ/rho0
            p = pJ * np.exp(gs[i] * s * rho0[i] / pJ)
            rho = rho0[i] * p / pJ
        return np.stack([rho, 0 * s, p / (g - 1)])
    return f


for V, name in ((0.0, "direct junction"), (0.25, "volume node")):
    net = Net(A, L, K=3, N=3, Nt=2, dt=0.2, gs=gs, V=V)
    node = None if V == 0 else np.array([0.9, pJ / (g - 1)])
    Uend, node = net.initial([rest_fun(i) for i in range(3)], node)
    x0 = net.guess(Uend, node)
    r0 = net.residual(x0, Uend, node)
    npipe = net.P * net.nU
    P = net.P
    if V == 0:
        # rows per tau node: C(P), M(P), T(P), mass, energy.  The thermal rows only fix the star densities, which
        # do not enter any flux at u*=0; at zero throughput they are singular for V=0 (t6_junction.py J8).
        jr = r0[npipe:].reshape(net.nj, 3 * P + 2)
        rr = max(np.max(np.abs(r0[:npipe])), np.max(np.abs(jr[:, :2 * P])), np.max(np.abs(jr[:, 3 * P:])))
        check("W1 %s: pipe rows, characteristic, pressure, mass and energy rows vanish at the rest state" % name, rr < 1e-13, "max |R| = %.1e" % rr)
        continue
    rr = np.max(np.abs(r0[:npipe]))
    check("W1 %s: pipe and node-balance rows vanish at the hydrostatic hot/cold rest state" % name,
          rr < 1e-13 and np.max(np.abs(r0[-2 * (net.ops.Nt + 1):])) < 1e-13, "max |R| = %.1e" % rr)
    umax = drift = worst = 0.0
    U0, node0 = Uend.copy(), node.copy()
    for n in range(3):
        Uend, node, x, hist = net.step(Uend, node, tol=1e-13)
        worst = max(worst, hist[-1])
        umax = max(umax, np.max(np.abs(Uend[:, :, 1, :])))
    drift = max(np.max(np.abs(Uend - U0)), np.max(np.abs(node - node0)))
    check("W2 %s: 3 implicit slabs (dt=0.2, acoustic CFL ~ 2.5): Newton converges, state stays at rest" % name,
          worst < 1e-13 and umax < 1e-12 and drift < 1e-12, "max |rho u| = %.1e, drift %.1e, Newton its last slab %d" % (umax, drift, len(hist) - 1))
    rng = np.random.default_rng(1)
    xs = net.guess(U0, node0)
    x, hist = newton(lambda x: net.residual(x, U0, node0), xs + 1e-3 * rng.standard_normal(xs.size), tol=1e-12)
    Up = net.unpack(x)[0].sum(axis=3)
    check("W3 %s: Newton started 1e-3 away (across the flow-reversal switch) returns to the rest state" % name,
          hist[-1] < 1e-12 and np.max(np.abs(Up - U0)) < 1e-10, "its %d, max |U-U_rest| = %.1e" % (len(hist) - 1, np.max(np.abs(Up - U0))))

res = []
for N in (2, 3, 4, 5, 6):
    net = Net(A, L, K=3, N=N, Nt=2, dt=0.2, gs=gs, V=0.0)
    Uend, _ = net.initial([rest_fun(i, "exp") for i in range(3)])
    res.append(np.max(np.abs(net.residual(net.guess(Uend, None), Uend, None)[:net.P * net.nU])))
check("W4 exponential (isothermal) hydrostatic state: pipe residual not round-off, spectral decay with N",
      res[0] > 1e-6 and all(res[k + 1] < 0.35 * res[k] for k in range(4)), "N=2..6: " + ", ".join("%.1e" % r for r in res))
finish()
