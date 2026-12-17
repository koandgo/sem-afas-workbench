"""How well does each measure point at the expert's setting? Full grids, no search."""
import sys,json; sys.path[:0]=[".","scripts","local"]
import numpy as np
from itertools import product
from baselines import guided_search as G, fast_search as F
D6=[d for d in product((-1,0,1),repeat=3) if sum(map(abs,d))==1]
def names():
    with np.load(F.BANK/'vol_01.npz') as z: new=[k for k in z.files if k not in ('tiles','lmin2')]
    return ['lmin','ptot','tenengrad','normvar','variance','laplacian','brenner','fft_midpass','variance_med3']+new
def quality(v,m):
    f=F.logs(v,m); c=np.array(G.center(v))+2; real=f[2:-2,2:-2,2:-2]; o=np.array(np.unravel_index(int(real.argmax()),real.shape))+2-c
    z=f[tuple(c)]; near=np.array([z-f[tuple(c+np.array(d))] for d in D6]); idx=np.stack(np.indices(real.shape),-1).reshape(-1,3)+2-c; r=np.sqrt((idx**2).sum(1)); w=real.ravel()
    g=np.pad(real,1,constant_values=-np.inf); n=np.array(real.shape)//2
    false=sum(1 for p in idx if np.abs(p).max()<=2 and p.any() and all(real[tuple(p+n)]>=g[tuple(p+n+1+np.array(d))] for d in D6))
    s=w.std(); rough=np.median(np.abs(np.diff(real,2,axis=0)))/s  # bumps relative to the whole range
    from scipy.stats import spearmanr
    return dict(top=float(np.abs(o).max()==0),within1=float(np.abs(o).sum()<=1),false=float(false>0),gap=float(near.min()/s),drop=float(np.median(near)),order=float(-spearmanr(r,w).statistic))
if __name__=="__main__":
    vs=sorted(G.difficulty()); Q={m:{v:quality(v,m) for v in vs} for m in names()}; json.dump(Q,open('outputs/claude_agents/measure_quality.json','w'))
    tab=[(m,*(np.mean([q[k] for q in Q[m].values()]) for k in ('top','within1','false','gap','order'))) for m in Q]
    print(f"{'measure':14s} peak=expert  within 1  false peak nearby  gap/range  order")
    for t in sorted(tab,key=lambda t:(-t[1],-t[5])): print(f"{t[0]:14s} {100*t[1]:5.0f}%      {100*t[2]:5.0f}%   {100*t[3]:5.0f}%            {t[4]:.3f}     {t[5]:.3f}")
