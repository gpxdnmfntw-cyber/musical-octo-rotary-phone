#!/usr/bin/env python3
"""Evidence for ADR 0035 (PLAN.md D35): mismatch of IF97 region 3 and eq. 15 in the vapour band.

For rho in [100, 125] kg/m^3 and T in [600, 700] K the script takes the eq. 15 (region 2) state
at (rho, T), finds the region-3 state with the same (rho, e) and prints the largest differences
in T, c^2 and c_v per temperature range. Reference implementation: the Python package `iapws`
(1.5.5 when the ADR was written), with numpy and scipy. Not part of the build or of CI.

Usage: python3 docs/decisions/evidence/0035_vapour_band_mismatch.py
Output recorded in ADR 0035, evidence E2. The range below 623.15 K is scanned from 600 K at
every density, which is below the lower edge T_low(rho) of the table at the upper densities;
the ADR therefore quotes the 5 K bins and not the overall maximum of that range.
"""
import numpy as np, warnings
warnings.filterwarnings("ignore")
from scipy.optimize import brentq
from iapws.iapws97 import _Region2, _Region3, _PSat_T, _P23_T
def r2_at_rhoT(rho,T):
    f=lambda p: 1.0/_Region2(T,p)["v"]-rho
    ps=np.linspace(8.0,26.0,73); p=None
    fp=None
    for q in ps:
        try: fq=f(q)
        except Exception: break
        if not np.isfinite(fq): break
        if fp is not None and fp<0<=fq:
            p=brentq(f,qp,q,xtol=1e-13); break
        fp,qp=fq,q
    if p is None: return None
    d=_Region2(T,p); d["P"]=p; d["u"]=d["h"]-p*1e3*d["v"]; return d
def r3(rho,T):
    d=_Region3(rho,T); d["u"]=d["h"]-d["P"]*1e3*d["v"]; return d
bins={"T<623.15":[], "623.15-650":[], "650-700 below B23":[], "650-700 above B23":[]}
sub={}
for rho in np.linspace(100,125,26):
    for T in np.linspace(600,700,201):
        a=r2_at_rhoT(rho,T)
        if a is None: continue
        try: T3=brentq(lambda t: r3(rho,t)["u"]-a["u"], T-8, T+8, xtol=1e-12)
        except Exception: continue
        b=r3(rho,T3)
        rec=(abs(T3-T), abs(b["w"]**2-a["w"]**2)/a["w"]**2, abs(b["cv"]-a["cv"])/a["cv"], rho, T, a["P"])
        if T<623.15:
            k="T<623.15"
        elif T<=650: k="623.15-650"
        else: k="650-700 below B23" if a["P"]<=_P23_T(T) else "650-700 above B23"
        bins[k].append(rec)
for k,v in bins.items():
    v=np.array(v)
    if len(v)==0: print(k,"none"); continue
    i=v[:,2].argmax(); j=v[:,0].argmax()
    print(f"{k:22s} n={len(v):5d} dT={v[:,0].max():.3f} K (rho={v[j,3]:.0f},T={v[j,4]:.1f}) c2={v[:,1].max()*100:.2f}% cv={v[:,2].max()*100:.2f}% (rho={v[i,3]:.0f},T={v[i,4]:.1f},p={v[i,5]:.2f} MPa)")
# finer below 623.15: by T
v=np.array(bins["T<623.15"])
for lo,hi in [(600,605),(605,610),(610,615),(615,620),(620,623.15)]:
    m=(v[:,4]>=lo)&(v[:,4]<hi)
    if m.any(): print(f"  {lo}-{hi}: dT={v[m,0].max():.3f} c2={v[m,1].max()*100:.2f}% cv={v[m,2].max()*100:.2f}%")
v=np.array(bins["623.15-650"])
for lo,hi in [(623.15,630),(630,640),(640,650.01)]:
    m=(v[:,4]>=lo)&(v[:,4]<hi)
    print(f"  {lo}-{hi}: dT={v[m,0].max():.3f} c2={v[m,1].max()*100:.2f}% cv={v[m,2].max()*100:.2f}%")
