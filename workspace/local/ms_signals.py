"""Signals for the model search: which mixes of brightness-free measurements respond to the knobs the same way in every training sample?

phi(sample, setting): the collaborator's 137 spectrum measurements, recorded images only.
  out  0..132 and 135: all are ratios of spectrum power, so unchanged by gain and offset. 133 (variance / mean^2), 134 (mean), 136 (total power) are dropped.
  in   everything, plus the RL agent's raw gradient energy
For every offset from the best setting, the training samples' responses (relative to their own best image) have a common part
and a part that differs between samples. directions() returns the mixes with the largest common/different ratio.
"""
import sys; sys.path[:0]=[".","scripts","local"]
from functools import lru_cache
from pathlib import Path
import numpy as np
VS=[f"vol_{i:02d}" for i in range(1,41)]
DAYS=((1,7),(8,13),(14,15),(16,17),(18,24),(25,31),(32,40)); DAY={f"vol_{i:02d}":k for k,(a,b) in enumerate(DAYS) for i in range(a,b+1)}
CHOOSE=[v for v in VS if DAY[v] in (0,2,4,6)]; SCORE=[v for v in VS if DAY[v] in (1,3,5)]; RASTER=VS[:13]
STRICT=np.r_[0:133,135]
@lru_cache(maxsize=None)
def phi(v,kind="out"):
    """(nz,nx,ny,features), recorded settings only, indexed like outputs/baselines/bank without its margin."""
    z=np.load(f"local/sem-afas-review/tables/{v}.npz"); off,F,h=z["off"].astype(int),z["F"].astype(np.float64),z["half"].astype(int)
    ok=(np.abs(off)<=h).all(1); out=np.full((*(2*h+1),F.shape[1]),np.nan); out[tuple((off[ok]+h).T)]=F[ok]; assert np.isfinite(out).all()
    with np.load(f"outputs/baselines/bank/{v}.npz") as b: s={k:np.log(np.maximum(b[k][2:-2,2:-2,2:-2].astype(float),1e-12)) for k in ("lmin2","lmin2_mean")}
    if kind=="out": return out[...,STRICT]
    return np.concatenate([out,s["lmin2"][...,None]],-1)
@lru_cache(maxsize=None)
def offsets(v): h=(np.array(phi(v).shape[:3])-1)//2; return np.stack(np.unravel_index(np.arange(np.prod(2*h+1)),2*h+1),1)-h
def directions(train,kind="out",k=4,ridge=.1,reach=4,raw=False):
    """Weights (features x k). Each sample and each distance shell counts equally."""
    P=[];key=[];W=[]
    for u in train:
        o=offsets(u); f=phi(u,kind).reshape(len(o),-1); c=f[np.flatnonzero((o==0).all(1))[0]]; m=np.abs(o).max(1)<=reach; d=np.abs(o[m]).max(1)
        P.append(f[m]-c); key.append((o[m]+9)@np.array([400,20,1])); n=np.bincount(d,minlength=reach+1); W.append(1/n[d])
    X,K,w=np.vstack(P),np.concatenate(key),np.concatenate(W); sd=np.sqrt((w[:,None]*X**2).sum(0)/w.sum())+1e-9; X=X/sd
    u,i=np.unique(K,return_inverse=True); cw=np.bincount(i,w); M=np.stack([np.bincount(i,w*X[:,j]) for j in range(X.shape[1])],1)/cw[:,None]
    mean=(cw[:,None]*M).sum(0)/cw.sum(); B=((M-mean)*cw[:,None]).T@(M-mean)/cw.sum(); R=X-M[i]; S=(R*w[:,None]).T@R/w.sum(); S+=ridge*np.trace(S)/len(S)*np.eye(len(S))
    from scipy.linalg import eigh
    val,vec=eigh(B,S); vec=vec[:,::-1][:,:k]; return vec/sd[:,None],val[::-1][:k]
def signal(v,w,kind="out"): return phi(v,kind)@w
if __name__=="__main__":
    from itertools import product
    bankn=["lmin2","lmin2_mean","lmin2_var"]; rows={}
    def stats(f):  # share of other images above the best one; does it beat its 26 neighbours?
        c=tuple((np.array(f.shape)-1)//2); nb=[f[tuple(np.array(c)+d)] for d in product((-1,0,1),repeat=3) if any(d)]; return (f>f[c]).sum(),int(max(nb)<f[c])
    for v in CHOOSE:
        with np.load(f"outputs/baselines/bank/{v}.npz") as b: rows[v]=[stats(b[k][2:-2,2:-2,2:-2]) for k in bankn]
    for ridge in (.03,.3,3.):
        for d in sorted({DAY[v] for v in CHOOSE}):
            w,val=directions([u for u in VS if DAY[u]!=d],ridge=ridge)
            if ridge==.3: print("day",d,"ratio",np.round(val,2))
            for v in CHOOSE:
                if DAY[v]==d:
                    f=signal(v,w)
                    for j in range(3):
                        g=f[...,j]; c=tuple((np.array(g.shape)-1)//2); r=min(stats(g),stats(-g)); rows[v].append(r)
    names=bankn+[f"mix{j} r{r}" for r in (.03,.3,3.) for j in range(3)]
    print("sample "+" ".join(f"{n:>12s}" for n in names)); order=list(range(3))
    for v in CHOOSE: print(v," ".join(f"{a:8d}{'*' if b else ' ':>4s}" for a,b in rows[v]))
