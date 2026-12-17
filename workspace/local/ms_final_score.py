"""Final table: every method on the same 1,794 starts, brightness out and in. Mean ± SD between samples; paired differences with 95% range over samples."""
import sys,json; sys.path[:0]=[".","local"]
from pathlib import Path
import numpy as np, ms_signals as S, ms_finish as M, ms_round2 as R2
from ms_search import starts
D=starts("all",999); V=list(D); OUTS="lmin1.5/mean2+hmin2/mean2"; INS="lmin1.5+hmin2"; rng=np.random.default_rng(0)
A=json.load(open("outputs/claude_agents/inner_starts.json"))["arms"]; old=lambda k:np.array([A[k]["inner"]["per"][v] for v in V])
T={"current search, trained | out":old("known corrected stop50"),"current search, trained | in":old("known raw stop50"),"current search, untrained | out":old("new corrected stop50"),"current search, untrained | in":old("new raw stop50"),
   "RL as published, recorded only | in":old("rl published"),"RL retrained on recorded | out":old("rl recorded corrected"),"RL retrained on recorded | in":old("rl recorded raw")}
E={}
for b,sc in (("out",OUTS),("in",INS)):
    E["climb | "+b]={v:[R2.go(v,a,sc) for _,a in D[v]] for v in V}
    for run,label in ((f"final_{b}","search 4 + climb"),(f"final_{b}_seed1","  other random numbers"),(f"final_{b}_raster","  search trained on samples 1-13 only")):
        if not Path(f"outputs/model_search/runs/{run}.jsonl").is_file(): continue
        Q=M.load(run)
        if all((v,o) in Q for v in V for o,_ in D[v]): E[f"{label} | {b}"]={v:[M.after_search(Q[v,o],.5,sc,cap=4) for o,_ in D[v]] for v in V}
E["climb on brightness alone | in"]={v:[R2.go(v,a,"mean") for _,a in D[v]] for v in V}
class Neg(dict): pass
base=M.field; M.field=lambda v,n: -base(v,"mean") if n=="dark" else base(v,n); E["climb on darkness alone | in"]={v:[R2.go(v,a,"dark") for _,a in D[v]] for v in V}
for k,e in E.items(): T[k]=np.array([np.mean(e[v],0) for v in V])*(100,1,100,100)
num=np.array([int(v[4:]) for v in V]); G={"all 40":num>0,"choosing 25":np.isin(V,S.CHOOSE),"scoring 15":np.isin(V,S.SCORE),"1-13":num<=13,"14-40":num>=14}
f=lambda t,m:f"{t[m,0].mean():5.1f} ± {t[m,0].std(ddof=1):4.1f} in {t[m,1].mean():4.1f} ± {t[m,1].std(ddof=1):3.1f}"
print(f"{'':44s}"+"".join(f"{g:>27s}" for g in G))
for k,t in T.items(): print(f"{k:44s}"+"".join(f"{f(t,m):>27s}" for m in G.values()))
def diff(a,b,m=None):
    m=G["all 40"] if m is None else m; r=[]
    for j in (0,1): d=(T[a][:,:2]-T[b][:,:2])[m,j]; q=np.percentile(d[rng.integers(len(d),size=(20000,len(d)))].mean(1),[2.5,97.5]); r.append(f"{d.mean():+.1f} ({q[0]:+.1f} to {q[1]:+.1f})")
    d=T[a][m,0]-T[b][m,0]; return f"{r[0]} points, images {r[1]}, better on {(d>0).sum()}, worse on {(d<0).sum()}"
print()
for b in ("out","in"):
    for a in ("search 4 + climb","climb"):
        for c in (f"current search, trained | {b}","RL as published, recorded only | in",f"RL retrained on recorded | {b}")+((f"climb | {b}",) if a!="climb" else ()):
            if f"{a} | {b}" in T:
                for g in ("all 40","scoring 15"): print(f"{a} | {b} minus {c} [{g}]: {diff(f'{a} | {b}',c,G[g])}")
for a in ("search 4 + climb","climb"):
    if a+" | in" in T:
        for g in ("all 40","1-13","14-40"): print(f"{a}: brightness in minus out [{g}]: {diff(a+' | in',a+' | out',G[g])}")
print("\nper sample, success: "+" / ".join(("search+climb out","climb out","search+climb in","RL in")))
cols=[T.get(k) for k in ("search 4 + climb | out","climb | out","search 4 + climb | in","RL as published, recorded only | in")]
print(" ".join(f"{v[4:]}:"+"/".join("--" if c is None else f"{c[i,0]:.0f}" for c in cols) for i,v in enumerate(V)))
for k,e in E.items():
    x=np.array([r for v in V for r in e[v]],float); print(f"{k:44s} pooled over starts {100*x[:,0].mean():.1f}% | refused request in {100*x[:,2].mean():.0f}% of searches | saw the answer and left {100*((x[:,3]==1)&(x[:,0]==0)).mean():.1f}% | never imaged it {100*(x[:,3]==0).mean():.1f}% | most images {x[:,1].max():.0f}")
json.dump({k:{v:t[i].tolist() for i,v in enumerate(V)} for k,t in T.items()},open("outputs/model_search/final_scores.json","w"),indent=1)
