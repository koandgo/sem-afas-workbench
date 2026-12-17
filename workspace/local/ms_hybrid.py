"""Hybrid on the choosing days: saved trained search until it is tau sure or has used `cap` images, then the climb. 8 starts per sample."""
import sys; sys.path[:0]=[".","local"]
import numpy as np, ms_finish as M, ms_round2 as R2
from ms_search import starts,table
D=starts("choose",8); B="lmin1.5/mean2+hmin2/mean2"; rng=np.random.default_rng(0)
base=M.per(D,lambda v,k,a:R2.go(v,a,B)); print(f"{'climb alone':44s} {M.show(base)}"); bt=M.per(D,lambda v,k,a:R2.go(v,a,B,"two")); print(f"{'climb alone + two steps out':44s} {M.show(bt)}")
for m in sys.argv[1:]:
    Q=M.load(m)
    for tau in (.3,.5):
        for cap in (4,7,10,14,24):
            t=M.per(D,lambda v,k,a:M.after_search(Q[v,k],tau,B,cap=cap)); d=t[:,0]-base[:,0]; e=t[:,1]-base[:,1]; q=np.percentile(d[rng.integers(25,size=(5000,25))].mean(1),[2.5,97.5])
            print(f"{m+f' to {tau:.0%} or {cap} images':44s} {M.show(t)} | vs climb {d.mean():+.1f} ({q[0]:+.1f} to {q[1]:+.1f}), images {e.mean():+.1f}",flush=True)
