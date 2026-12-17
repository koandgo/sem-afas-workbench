"""Round 4 check, all 40 samples, 1,794 starts: climb alone and search 4 + climb, for the old score (mean2) and the pick (noise),
on unaltered images, contrast-altered images and contrast-plus-offset images. The search part is the saved run on the same images."""
import sys,json; sys.path[:0]=[".","local"]
import numpy as np, ms_finish as M, ms_round2 as R2, ms_offset as O, ms_signals as S
from ms_search import starts
D=starts("all",999); V=list(D); num=np.array([int(v[4:]) for v in V]); sc=np.isin(V,S.SCORE); rng=np.random.default_rng(0); T={}
RUN={"plain":"final_out","gain":"final_out_gain","both":"final_out_both"}
for mode in ("plain","gain","both"):
    Q=M.load(RUN[mode])
    for name in ("mean2","noise"):
        M.field=lambda v,n,mode=mode: O.field(v,n,mode)
        T[name,"climb",mode]=M.per(D,lambda v,k,a:R2.go(v,a,name)); T[name,"search 4 + climb",mode]=M.per(D,lambda v,k,a:M.after_search(Q[v,k],.5,name,cap=4))
        for how in ("climb","search 4 + climb"):
            t=T[name,how,mode]; print(f"{name:6s} {how:17s} {mode:6s} all 40 {M.show(t)} | scoring 15 {t[sc,0].mean():.1f} | 1-13 {t[num<=13,0].mean():.1f} | 14-40 {t[num>=14,0].mean():.1f}",flush=True)
def d(a,b,m=None):
    m=np.ones(40,bool) if m is None else m; x=(T[a]-T[b])[m,0]; q=np.percentile(x[rng.integers(len(x),size=(20000,len(x)))].mean(1),[2.5,97.5]); return f"{x.mean():+.1f} ({q[0]:+.1f} to {q[1]:+.1f})"
print("\nnoise minus mean2, search 4 + climb:", {m:d(("noise","search 4 + climb",m),("mean2","search 4 + climb",m)) for m in ("plain","gain","both")})
print("noise, search 4 + climb, offset images minus unaltered:",d(("noise","search 4 + climb","both"),("noise","search 4 + climb","plain")))
A=json.load(open("outputs/claude_agents/inner_starts.json"))["arms"]
for k,b in (("known corrected stop50","current search, trained, brightness out"),("rl published","RL as published"),("rl recorded corrected","RL retrained, brightness out")):
    r=np.array([A[k]["inner"]["per"][v] for v in V]); x=T["noise","search 4 + climb","plain"][:,0]-r[:,0]
    for g,m in (("all 40",np.ones(40,bool)),("scoring 15",sc)):
        y=x[m]; q=np.percentile(y[rng.integers(len(y),size=(20000,len(y)))].mean(1),[2.5,97.5]); print(f"noise winner minus {b} [{g}]: {y.mean():+.1f} ({q[0]:+.1f} to {q[1]:+.1f}), images {(T['noise','search 4 + climb','plain'][m,1]-r[m,1]).mean():+.1f}, better on {(y>0).sum()}, worse on {(y<0).sum()}")
t=T["noise","search 4 + climb","plain"]; print("per sample, noise winner / mean2 winner:"," ".join(f"{v[4:]}:{a:.0f}/{b:.0f}" for v,a,b in zip(V,t[:,0],T['mean2','search 4 + climb','plain'][:,0])))
json.dump({" | ".join(k):{v:t[i].tolist() for i,v in enumerate(V)} for k,t in T.items()},open("outputs/model_search/round4_scores.json","w"),indent=1)
