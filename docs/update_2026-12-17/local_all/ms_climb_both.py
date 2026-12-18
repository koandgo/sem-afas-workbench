"""The untrained climb with and without the brightness correction, choosing days, all inner starts"""
import sys; sys.path[:0]=[".","local"]
import numpy as np, ms_finish as M, ms_round2 as R2
from ms_search import starts
D=starts("choose",999)
for a in (("lmin2",),("lmin1.5",),("hmin2",),("lmin1.5","hmin2")):
    for c,l in (("/mean2","out"),("","in")):
        n="+".join(x+c for x in a); t=M.per(D,lambda v,k,s:R2.go(v,s,n)); print(f"{'+'.join(a):16s} brightness {l:3s} {M.show(t)} | low "+" ".join(f"{v[4:]}:{x:.0f}" for v,x in zip(D,t[:,0]) if x<80),flush=True)
