"""Round 2 on the choosing days: score mixes, a learned score, and ways to spend the images the climb leaves over."""
import sys; sys.path[:0]=[".","local"]
from functools import lru_cache
import numpy as np, ms_signals as S, ms_finish as M, ms_scores as C
from ms_search import starts
FEAT=("lmin1","lmin1.5","lmin2","lmin3","lmin4","hmin2","hmin3","lcross1","vario4","vario8","dog2.5","fmin13")
E6=M.SIX
@lru_cache(maxsize=None)
def pairs(v):
    """neighbouring images within 3 steps of the best one where one is closer to it: feature difference closer minus farther"""
    f=np.stack([C.field(v,a+"/mean2") for a in FEAT],-1); c=(np.array(f.shape[:3])-1)//2; X=[];w=[]
    for i in np.ndindex(*f.shape[:3]):
        o=np.array(i)-c
        if np.abs(o).max()>3: continue
        for a in range(3):
            if o[a]==0: continue
            j=list(i); j[a]-=int(np.sign(o[a])); X.append(f[tuple(j)]-f[i]); w.append(1/(1+np.abs(np.array(j)-c).sum())**2)   # pairs near the answer count most
    w=np.array(w); return np.array(X),w/w.sum()
@lru_cache(maxsize=None)
def weights(day,reg,only):
    from scipy.optimize import minimize
    t=[u for u in S.VS if S.DAY[u]!=day and (only!="raster" or u in S.RASTER)]; X=np.vstack([pairs(u)[0] for u in t]); w=np.concatenate([pairs(u)[1] for u in t])/len(t); s=np.sqrt((w[:,None]*X**2).sum(0)); X=X/s
    fn=lambda b:((w*np.logaddexp(0,-X@b)).sum()+reg*((b-b.mean())**2).sum()+.1*reg*(b**2).sum(),-(X*(w/(1+np.exp(X@b)))[:,None]).sum(0)+2*reg*(b-b.mean())+.2*reg*b)
    return minimize(fn,np.ones(len(FEAT))/len(FEAT),jac=True,method="L-BFGS-B",bounds=[(0,None)]*len(FEAT)).x/s
base=C.field
@lru_cache(maxsize=None)
def field(v,name):
    if not name.startswith("learned"): return base(v,name)
    _,reg,only=name.split(":"); return np.stack([base(v,a+"/mean2") for a in FEAT],-1)@weights(S.DAY[v],float(reg),only)
M.field=field
def extra(sc,cur,how):
    """after the climb: spend what is left looking a bit further out, climb again if something better turns up"""
    sets=dict(two=[tuple(2*np.array(d)) for d in E6],diag=[(a,b,c) for a in (-1,0,1) for b in (-1,0,1) for c in (-1,0,1) if abs(a)+abs(b)+abs(c)==2])
    while True:
        for d in sets[how]:
            p=M.add(cur,d)
            if p in sc.seen: continue
            if sc.n>=sc.limit-1: return sc.top()
            sc.look(p)
            if sc.seen[p] is not None and sc.seen[p]>sc.seen[cur]: cur=M.climb(sc,p); break
        else: return cur
def go(v,a,name,how=None):
    sc=M.Scope(v,name,a); sc.look(a); cur=M.climb(sc,a); return sc.end(extra(sc,cur,how) if how else cur)
if __name__=="__main__":
    D=starts("choose",999); low=lambda t:" ".join(f"{v[4:]}:{a:.0f}" for v,a in zip(D,t[:,0]) if a<80)
    for n in ("lmin1.5/mean2","hmin2/mean2","lmin1.5/mean2+hmin2/mean2","lmin1.5/mean2+lmin3/mean2","lmin1.5/mean2+lmin3/mean2+hmin2/mean2","lcross1/mean2+lmin3/mean2+hmin2/mean2","learned:0.001:all","learned:0.01:all","learned:0.1:all","learned:0.01:raster","learned:0.1:raster"):
        for how in (None,"two","diag"): t=M.per(D,lambda v,k,a:go(v,a,n,how)); print(f"{n:40s} {how or 'plain':5s} {M.show(t)} | low {low(t)}",flush=True)
    print("weights",dict(zip(FEAT,np.round(weights(4,.01,"all"),2))))
