"""Candidate D: start + six probes one step away, learned jump, then neighbour checks. Fair rules, days held out, 25 images.

Jumps come from outputs/xgboost_test/preds_<day>.npz (local/xgb_vs_hgb.py): trained on recorded images of other-day samples only.
Finish: hill climb on one sharpness score from everything imaged so far; unseen neighbours are tried in an order:
  fixed    focus+, focus-, x+, x-, y+, y-
  leaning  the side the unrounded jump leans to first (the review's "most promising direction first")
A refused request costs an image. Going back to the answer costs one. The answer is the best-scoring image that was taken."""
import sys,csv,json; sys.path[:0]=[".","local"]
from pathlib import Path
import numpy as np, ms_signals as S
NAMES=("03-29","04-03","08-24","08-27","10-08","10-29","10-31"); E=np.eye(3,dtype=int); SIX=[s*E[a] for a in range(3) for s in (1,-1)]
def score(v,kind):
    if kind=="mix":
        w,_=S.directions([u for u in S.VS if S.DAY[u]!=S.DAY[v]],k=1); f=S.signal(v,w)[...,0]; ref=[S.signal(u,w)[...,0] for u in S.VS if S.DAY[u]!=S.DAY[v]]
        return f*np.sign(np.mean([r[tuple((np.array(r.shape)-1)//2)]-r.mean() for r in ref]))          # sign from training samples
    with np.load(f"outputs/baselines/bank/{v}.npz") as z: return np.log(np.maximum(z[kind][2:-2,2:-2,2:-2].astype(float),1e-12))
def episode(f,c,start,u,order,limit=25):
    """start and the answer are offsets from the best setting; the controller only ever uses differences between them"""
    seen={}; n=0; at=None
    def look(p):
        nonlocal n,at
        n+=1; i=tuple(np.array(p)+c); ok=all(0<=a<b for a,b in zip(i,f.shape)); seen[tuple(p)]=f[i] if ok else None; at=tuple(p)
    s=np.array(start); look(s)
    for d in SIX: look(s+d)
    goal=s-np.rint(u).astype(int); lean=(s-u)-goal
    if tuple(goal) not in seen: look(goal)
    best=lambda:max((p for p in seen if seen[p] is not None),key=lambda p:seen[p])
    land=tuple(goal) if seen[tuple(goal)] is not None else best()
    cur=land; nb=sorted(SIX,key=lambda d:-float(np.dot(d,lean))) if order=="leaning" else SIX
    while n<limit-1:
        cur=best() if seen[best()]>seen[cur] else cur; todo=[tuple(np.array(cur)+d) for d in nb if tuple(np.array(cur)+d) not in seen]
        if not todo: break
        look(todo[0])
    cur=best(); return cur==(0,0,0),n+(at!=cur),any(x is None for x in seen.values()),(0,0,0) in seen
def run(lib="hgb",kind="clean",sc="mix",order="leaning",days=None):
    T={}
    for d in NAMES:
        p=Path(f"outputs/xgboost_test/preds_{d}.npz")
        if not p.is_file(): continue
        z=np.load(p); U=z[f"{lib}|{kind}"]; F={v:score(v,sc) for v in set(z["vols"])}
        for v,s,u in zip(z["vols"],z["starts"],U): f=F[v]; T.setdefault(str(v),[]).append(episode(f,(np.array(f.shape)-1)//2,s,u,order))
    return {v:np.mean(np.array(r,float),0)*(100,1,100,100) for v,r in sorted(T.items())}
if __name__=="__main__":
    only=S.CHOOSE if "final" not in sys.argv else S.VS
    for lib in ("hgb","xgb"):
        for kind,scs in (("clean",("mix","lmin2_mean")),("bright",("lmin2",))):
            for sc in scs:
                for o in ("fixed","leaning"):
                    t=run(lib,kind,sc,o); a=np.array([t[v] for v in t if v in only]); print(f"{lib} {kind:6s} {sc:10s} {o:8s} {a[:,0].mean():5.1f} ± {a[:,0].std(ddof=1):4.1f}% in {a[:,1].mean():4.1f} ± {a[:,1].std(ddof=1):.1f} ({len(a)} samples) best imaged {a[:,3].mean():.0f}%")
