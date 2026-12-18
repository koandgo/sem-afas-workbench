"""Which brightness-free score should the climb use? Choosing days only, all inner starts, same climb for every score.
/mean2 = divided by mean brightness squared (cancels gain). /noise = divided by the noise power at the highest frequencies (cancels gain and offset)."""
import sys,csv,time; sys.path[:0]=[".","local"]
from functools import lru_cache
from pathlib import Path
import numpy as np, ms_signals as S, ms_finish as M
@lru_cache(maxsize=None)
def parts(v):
    with np.load(f"outputs/baselines/bank/{v}.npz") as z: b={k:np.log(np.maximum(z[k][2:-2,2:-2,2:-2].astype(float),1e-12)) for k in z.files if k!="tiles"}
    f=S.phi(v,"in"); b["noise"]=f[...,135]+f[...,136]-np.log(388**2); b["mean"]=np.log(f[...,134]*255); b["radial"]=f[...,:20]; b["polar"]=f[...,20:116]; return b
@lru_cache(maxsize=None)
def field(v,name):
    """'a+b' adds log scores; each term is score/mean2, score/noise, score/mean1, a plain name, or polar:lo-hi (weakest direction, already divided by noise)"""
    p=parts(v); out=0
    for t in name.split("+"):
        if t.startswith("polar"): lo,hi=map(int,t[6:].split("-")); q=p["polar"].reshape(*p["polar"].shape[:3],12,8)[...,lo:hi,:].mean(-2); out=out+q.min(-1); continue
        a,_,d=t.partition("/"); x=p[a]; out=out+(x-{"":0,"mean2":2*p["mean"],"mean1":p["mean"],"noise":p["noise"],"noise.5":.5*p["noise"]}[d])
    return out
M.field=field
if __name__=="__main__":
    from ms_search import starts
    D=starts("choose",999); rows=[]
    names=[f"{a}/{d}" for d in ("mean2","noise") for a in ("lmin1.5","lmin2","lmin3","lmin4","lcross1","lcross2","hmin2","tile_geo","tile_med","vario4","vario8","dog1.6","dog2.5","fmin13","fmin29","kp_top")]+["lmin2/mean1","lmin2/noise.5","polar:3-7","polar:4-8","polar:5-9","polar:2-10"]
    g=Path("outputs/model_search/scores_round1.csv")
    for n in names:
        t=M.per(D,lambda v,k,a:M.from_start(v,a,n)); rows.append((n,t)); print(f"{n:16s} {M.show(t)} | low "+" ".join(f"{v[4:]}:{a:.0f}" for v,a in zip(D,t[:,0]) if a<80),flush=True)
    with g.open("w",newline="") as h: w=csv.writer(h); w.writerow(["score","success","sd","images",*D]); [w.writerow([n,*np.round([t[:,0].mean(),t[:,0].std(ddof=1),t[:,1].mean(),*t[:,0]],1)]) for n,t in rows]
