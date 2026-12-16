"""T6 check (a): discrete conservation at a junction to round-off (space-time Chebyshev DG, Euler network).

Three pipes of different area meet at a node; far ends are walls, so total mass and energy of the
network must be constant. Checked for the direct junction (V=0) and the volume node (V>0):
 N1  Newton converges; per slab the change of total mass / energy is at round-off
 N2  time-integrated junction fluxes: sum_i A_i int f(q*_i) = 0 (V=0) or = -V*[Y_J] (V>0), to round-off
 N3  junction entropy production >= 0 at every tau node (V>0: including the node storage term)
 N4  momentum is NOT conserved at a junction (wall reaction force); reported
 N5  negative control: balances imposed on f(q*_i) while the pipes receive a Rusanov flux between q*_i and
     their own trace (the flux that is balanced is not the flux that is used) -> conservation defect
"""
import numpy as np
from t6_common import check, finish
from t6_net import Net

g = 1.4
A = [1.0, 0.6, 0.8]
L = [1.0, 0.8, 1.2]
U0 = [-0.24, 0.20, 0.15]            # pipe 1 flows towards the node, pipes 2 and 3 away from it
assert abs(sum(a * u for a, u in zip(A, U0))) < 1e-15


def init_fun(i):
    def f(s):
        x = s / L[i]
        rho = 1.0 + 0.05 * np.exp(-((x - 0.5) / 0.2) ** 2) * (1 if i == 0 else -0.5)
        p = 1.0 + 0.08 * np.exp(-((x - 0.5) / 0.2) ** 2) * (1 if i == 0 else 0.3)
        u = U0[i] * (1 - x) ** 2 * (1 + 2 * x)          # smooth, zero at the wall
        return np.stack([rho, rho * u, p / (g - 1) + 0.5 * rho * u * u])
    return f


def run(V, jflux, nslab=5, Kloss=None):
    net = Net(A, L, K=3, N=3, Nt=2, dt=0.06, V=V, jflux=jflux, Kloss=Kloss)
    Uend, node = net.initial([init_fun(i) for i in range(3)], node=None if V == 0 else np.array([1.0, 1.0 / (g - 1)]))
    tot0 = net.totals(Uend, node)
    worst = dict(newton=0.0, mass=0.0, energy=0.0, jm=0.0, je=0.0, ent=np.inf, mom=0.0)
    for n in range(nslab):
        tot_a = net.totals(Uend, node)
        node_a = None if node is None else node.copy()
        Uend, node, x, hist = net.step(Uend, node)
        tot_b = net.totals(Uend, node)
        netflux, ent, Wf = net.junction_integrals(x)
        worst["newton"] = max(worst["newton"], hist[-1])
        worst["mass"] = max(worst["mass"], abs(tot_b[0] - tot_a[0]) / tot0[0])
        worst["energy"] = max(worst["energy"], abs(tot_b[2] - tot_a[2]) / tot0[2])
        stor = np.zeros(2) if V == 0 else V * (node - node_a)
        worst["jm"] = max(worst["jm"], abs(netflux[0] + stor[0]))
        worst["je"] = max(worst["je"], abs(netflux[2] + stor[1]))
        worst["mom"] = max(worst["mom"], abs(netflux[1]))
        worst["ent"] = min(worst["ent"], ent.min())
        worst["umin"] = np.min(np.abs(Wf[:, 1]))
    return worst


for V, name in ((0.0, "direct junction V=0"), (0.3, "volume node V=0.3")):
    w = run(V, "exact")
    check("N1 %s: Newton converged in every slab" % name, w["newton"] < 1e-12, "max |R| %.1e" % w["newton"])
    check("N1 %s: total mass and energy conserved to round-off" % name, w["mass"] < 5e-14 and w["energy"] < 5e-14,
          "rel. change per slab: mass %.1e, energy %.1e" % (w["mass"], w["energy"]))
    check("N2 %s: time-integrated junction mass/energy balance at round-off" % name, w["jm"] < 5e-14 and w["je"] < 5e-14,
          "mass %.1e, energy %.1e" % (w["jm"], w["je"]))
    check("N3 %s: no flow reversal in the test; junction entropy production >= 0 at every tau node" % name,
          w["umin"] > 1e-2 and w["ent"] > -1e-13, "min production %.2e, min |u*| %.3f" % (w["ent"], w["umin"]))
    check("N4 %s: momentum flux sum is not zero (wall reaction), as derived" % name, w["mom"] > 1e-3, "int sum A f_mom dt = %.3e" % w["mom"])

w = run(0.0, "exact", Kloss=np.array([0.5, 1.0, 2.0]))
check("N1 direct junction with form losses K=(0.5,1,2): conservation at round-off, production > 0",
      w["mass"] < 5e-14 and w["energy"] < 5e-14 and w["ent"] > 1e-5, "mass %.1e energy %.1e min production %.2e" % (w["mass"], w["energy"], w["ent"]))

w = run(0.0, "rusanov")
check("N5 negative control (balanced flux differs from the flux used): conservation defect >> round-off",
      w["newton"] < 1e-12 and min(w["mass"], w["energy"]) > 1e-11, "mass %.1e, energy %.1e" % (w["mass"], w["energy"]))
finish()
