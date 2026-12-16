"""T3 check 0: the IF97 evaluator used by all other T3 checks is trustworthy.

1. Reproduces the computer-program verification values printed in the IAPWS
   R7-97(2012) release for regions 1, 2, 2-metastable, 3 and the saturation
   pressure (to the 9 significant digits printed).
2. Agrees with the region functions of the independent PyPI package ``iapws``
   on random in-range states (tight relative tolerance).
3. Documents (and asserts) a behaviour of the package that would silently
   corrupt metastable studies: its region functions clamp negative pressures.
"""
import numpy as np
from iapws import iapws97 as pk
import iapws

import t3_common as tc

chk = tc.Check("t3_if97_evaluator")
print(f"  iapws package version {iapws.__version__}")


def rel(a, b):
    return abs(a - b) / abs(b)


# --- 1. release verification values (9 significant digits) -----------------
# (T [K], p [MPa]) -> v [m3/kg], h [kJ/kg], u [kJ/kg], s [kJ/kg/K], cp, w [m/s]
V1 = {(300, 3): (0.100215168e-2, 0.115331273e3, 0.112324818e3, 0.392294792, 0.417301218e1, 0.150773921e4),
      (300, 80): (0.971180894e-3, 0.184142828e3, 0.106448356e3, 0.368563852, 0.401008987e1, 0.163469054e4),
      (500, 3): (0.120241800e-2, 0.975542239e3, 0.971934985e3, 0.258041912e1, 0.465580682e1, 0.124071337e4)}
V2 = {(300, 0.0035): (0.394913866e2, 0.254991145e4, 0.241169160e4, 0.852238967e1, 0.191300162e1, 0.427920172e3),
      (700, 0.0035): (0.923015898e2, 0.333568375e4, 0.301262819e4, 0.101749996e2, 0.208141274e1, 0.644289068e3),
      (700, 30): (0.542946619e-2, 0.263149474e4, 0.246861076e4, 0.517540298e1, 0.103505092e2, 0.480386523e3)}
V2M = {(450, 1): (0.192516540, 0.276881115e4, 0.257629461e4, 0.656660377e1, 0.276349265e1, 0.498408101e3),
       (440, 1): (0.186212297, 0.274015123e4, 0.255393894e4, 0.650218759e1, 0.298166443e1, 0.489363295e3),
       (450, 1.5): (0.121685206, 0.272134539e4, 0.253881758e4, 0.629170440e1, 0.362795578e1, 0.481941819e3)}
# (T [K], rho [kg/m3]) -> p [MPa], h, u, s, cp, w
V3 = {(650, 500): (0.255837018e2, 0.186343019e4, 0.181226279e4, 0.405427273e1, 0.138935717e2, 0.502005554e3),
      (650, 200): (0.222930643e2, 0.237512401e4, 0.226365868e4, 0.485438792e1, 0.446579342e2, 0.383444594e3),
      (750, 500): (0.783095639e2, 0.225868845e4, 0.210206932e4, 0.446971906e1, 0.634165359e1, 0.760696041e3)}
VSAT = {300: 0.353658941e-2, 500: 0.263889776e1, 600: 0.123443146e2}

worst = 0.0
for tab, reg in ((V1, "1"), (V2, "2"), (V2M, "2m")):
    for (T, p), ref in tab.items():
        st = tc.state_pT(reg, p * 1e6, float(T))
        got = (st["v"], st["h"] / 1e3, st["e"] / 1e3, st["s"] / 1e3, st["cp"] / 1e3,
               np.sqrt(st["c2"]))
        worst = max(worst, max(rel(g, r) for g, r in zip(got, ref)))
for (T, rho), ref in V3.items():
    st = tc.region3(float(rho), float(T))
    got = (st["p"] / 1e6, st["h"] / 1e3, st["e"] / 1e3, st["s"] / 1e3, st["cp"] / 1e3,
           np.sqrt(st["c2"]))
    worst = max(worst, max(rel(g, r) for g, r in zip(got, ref)))
for T, ref in VSAT.items():
    worst = max(worst, rel(tc.psat(float(T)) / 1e6, ref))
chk.ok(worst < 6e-9, f"release verification values (regions 1, 2, 2m, 3, psat): "
                     f"max rel. deviation {worst:.2e} < 6e-9 (9 printed digits)")

# --- 2. agreement with the package's region functions on random states -----
rng = np.random.default_rng(1)
worst = 0.0
keys = (("v", "v", 1.0), ("h", "h", 1e3), ("s", "s", 1e3), ("cp", "cp", 1e3),
        ("cv", "cv", 1e3), ("alpha", "alfav", 1.0), ("kT", "kt", 1e-6))
for _ in range(300):
    T = rng.uniform(273.15, 623.15)
    p = rng.uniform(float(tc.psat(T)), 100e6)
    a, b = tc.region1(p, T), pk._Region1(T, p / 1e6)
    worst = max(worst, max(rel(float(a[k]), float(b[kk]) * f) for k, kk, f in keys))
    T = rng.uniform(273.15, 1073.15)
    pmax = float(tc.psat(T)) if T < 623.15 else 10e6
    p = rng.uniform(611.657, pmax)
    a, b = tc.region2(p, T), pk._Region2(T, p / 1e6)
    worst = max(worst, max(rel(float(a[k]), float(b[kk]) * f) for k, kk, f in keys))
    a, b = tc.region2m(p, T), pk._Region2_meta(T, p / 1e6)
    worst = max(worst, max(rel(float(a[k]), float(b[kk]) * f) for k, kk, f in keys))
    T = rng.uniform(623.15, 800.0)
    rho = rng.uniform(150.0, 650.0)
    a, b = tc.region3(rho, T), pk._Region3(rho, T)
    worst = max(worst, rel(float(a["p"]), float(b["P"]) * 1e6),
                max(rel(float(a[k]), float(b[kk]) * f) for k, kk, f in keys[1:]))
chk.ok(worst < 1e-9, f"agreement with iapws region functions on 1200 random in-range "
                     f"states: max rel. deviation {worst:.2e} < 1e-9")

# --- 3. the package clamps negative pressures (so it is NOT used directly) --
a = pk._Region1(300.0, -10.0)
b = pk._Region1(300.0, pk.Pmin)
chk.ok(float(a["v"]) == float(b["v"]),
       "iapws._Region1 silently clamps p < 0 to the triple-point pressure "
       "(documented pitfall; t3_common implements the equations without clamping)")
own = tc.region1(-10e6, 300.0)
chk.ok(float(own["v"]) > float(b["v"]) and float(own["kT"]) > 0,
       f"own region-1 evaluation at p = -10 MPa, 300 K is the polynomial continuation "
       f"(rho = {float(own['rho']):.3f} kg/m3 < rho(p_t) = {1 / float(b['v']):.3f})")

# --- 4. inversions round-trip ----------------------------------------------
st = tc.region1(5e6, 450.0)
inv = tc.invert_rho_e("1", st["rho"], st["e"], 6e6, 440.0)
chk.ok(abs(float(inv["p"]) - 5e6) < 5.0 and abs(float(inv["T"]) - 450.0) < 1e-9,
       "(rho, e) -> (p, T) inversion round-trips in region 1 "
       f"(dp = {float(inv['p']) - 5e6:.1e} Pa, dT = {float(inv['T']) - 450.0:.1e} K)")
st = tc.region2(1e5, 400.0)
inv = tc.invert_rho_e("2", st["rho"], st["e"], 1.1e5, 410.0)
chk.ok(abs(float(inv["p"]) / 1e5 - 1) < 1e-11 and abs(float(inv["T"]) - 400.0) < 1e-9,
       "(rho, e) -> (p, T) inversion round-trips in region 2")
chk.finish()
