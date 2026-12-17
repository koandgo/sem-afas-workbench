"""Climb and neighbour check, alone or after a saved map search. Every request is replayed under the fair rules:
start, refused requests and the return to the answer each cost one image; 25 at most; the answer is always an image that was taken.

climb(look, seen, cur, ...) knows only: positions relative to the start, scores of images taken, which requests were refused."""
import sys,json; sys.path[:0]=[".","local"]
from functools import lru_cache
from pathlib import Path
import numpy as np
E=np.eye(3,dtype=int); SIX=[tuple(s*E[a]) for a in range(3) for s in (1,-1)]; add=lambda p,d:tuple(int(a+b) for a,b in zip(p,d))
@lru_cache(maxsize=None)
def field(v,name):
    with np.load(f"outputs/baselines/bank/{v}.npz") as z: return np.log(np.maximum(z[name][2:-2,2:-2,2:-2].astype(float),1e-12))
class Scope:
    """Holds the truth; hands out scores only."""
    def __init__(s,v,name,start,limit=25): s.f=field(v,name); s.seen={}; s.n=0; s.at=None; s.limit=limit; s.best=tuple((a-1)//2 for a in s.f.shape)
    def look(s,p): s.n+=1; s.at=p; s.seen[p]=float(s.f[p]) if all(0<=a<b for a,b in zip(p,s.f.shape)) else None; return s.seen[p]
    def top(s): return max((p for p in s.seen if s.seen[p] is not None),key=lambda p:s.seen[p])
    def end(s,ans): return ans==s.best,s.n+(s.at!=ans),any(x is None for x in s.seen.values()),s.best in s.seen
def slope(sc,cur):
    """Direction in which the score rises, from a distance-weighted straight-line fit to the images taken so far"""
    P=[p for p in sc.seen if sc.seen[p] is not None]; X=np.array(P,float)-cur; y=np.array([sc.seen[p] for p in P]); w=np.exp(-np.abs(X).max(1)/1.5); A=np.c_[X,np.ones(len(X))]*w[:,None]
    return np.linalg.solve(A.T@A+.05*np.eye(4),A.T@(w*(y-sc.seen[cur])))[:3]
def climb(sc,cur,order="slope",anywhere=True,margin=0.):
    """Move to any better image, stop when all six neighbours of the best one were tried, keep one image for going back."""
    while sc.n<sc.limit-1:
        if sc.seen.get(cur) is None:
            if cur not in sc.seen: sc.look(cur)
            if sc.seen[cur] is None: cur=sc.top()
            continue
        pool=[p for p in sc.seen if sc.seen[p] is not None and (anywhere or max(abs(a-b) for a,b in zip(p,cur))<=1)]; b=max(pool,key=lambda p:sc.seen[p])
        if sc.seen[b]>sc.seen[cur]+margin: cur=b
        nb=[d for d in SIX if add(cur,d) not in sc.seen]
        if not nb: break
        if order=="slope": g=slope(sc,cur); nb.sort(key=lambda d:-float(np.dot(d,g)))
        sc.look(add(cur,nb[0]))
    if sc.seen.get(cur) is None: cur=sc.top()
    return cur
def from_start(v,start,name="lmin2_mean",**kw): sc=Scope(v,name,start); sc.look(start); return sc.end(climb(sc,start,**kw))
def after_search(q,tau,name="lmin2_mean",cap=24,**kw):
    """First part: the saved search until it is tau certain (or cap requests). Second part: climb from its favourite."""
    sc=Scope(q["sample"],name,None); n=min(cap,len(q["asked"])); i=next((i for i in range(n) if q["imaged"][i] and q["certainty"][i]>=tau),n-1)
    for p in q["asked"][:i+1]: sc.look(tuple(p))
    return sc.end(climb(sc,tuple(q["favourite"][i]),**kw))
def load(name): return {(q["sample"],q["order"]):q for q in map(json.loads,open(f"outputs/model_search/runs/{name}.jsonl"))}
def per(D,fn): return np.array([np.mean([fn(v,o,a) for o,a in D[v]],0) for v in D])*(100,1,100,100)
show=lambda t:f"{t[:,0].mean():5.1f} ± {t[:,0].std(ddof=1):4.1f}% in {t[:,1].mean():4.1f} ± {t[:,1].std(ddof=1):3.1f} | imaged {t[:,3].mean():.0f}%"
if __name__=="__main__":
    from ms_search import starts,table
    D=starts("choose",8); r=table("outputs/two_settings/known_corrected.jsonl","choose",8); print(f"{'reference':52s} {show(r)}")
    for nm in ("lmin2_mean","lmin2_var"):
        for o in ("fixed","slope"): print(f"{'climb from start, '+nm+', '+o:52s} {show(per(D,lambda v,k,a:from_start(v,a,nm,order=o)))}")
    for m in sys.argv[1:]:
        Q=load(m)
        for tau in (.3,.5,.8):
            for anywhere in (True,False): t=per(D,lambda v,k,a:after_search(Q[v,k],tau,anywhere=anywhere)); print(f"{m+f' until {tau:.0%}, then climb '+('(any)' if anywhere else '(local)'):52s} {show(t)}")
