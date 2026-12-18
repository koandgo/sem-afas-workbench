"""Round 5 check. Score 'black': each term divided by (mean - black level)^2, black level from the image itself (0 where the fit fails,
which is the old mean2 score). Choosing days on unaltered images first (the decision), then all 40 on every kind of image."""
import sys,json; sys.path[:0]=[".","local"]
from functools import lru_cache
import numpy as np, ms_finish as M, ms_round2 as R2, ms_offset as O, ms_signals as S
from ms_search import starts
@lru_cache(maxsize=None)
def B(v): return dict(np.load(f"outputs/model_search/black/{v}.npz"))
def field(v,name,mode):
    if name!="black": return O.field(v,name,mode)
    z=B(v); b=np.nan_to_num(z[mode+"_black"],nan=0.); return O.parts(v,mode)["s"]-4*np.log(np.maximum(z[mode+"_mean"]-b,1.))
RUN={"plain":"final_out","gain":"final_out_gain","both":"final_out_both"}; rng=np.random.default_rng(0)
def per(split,mode,name,how):
    D=starts(split,999); M.field=lambda v,n: field(v,n,mode)
    if how=="climb": return D,M.per(D,lambda v,k,a:R2.go(v,a,name))
    Q=M.load(RUN[mode]); return D,M.per(D,lambda v,k,a:M.after_search(Q[v,k],.5,name,cap=4))
if __name__=="__main__":
    print("fits that failed:",f"{np.mean([np.isnan(B(v)['plain_black']).mean() for v in S.VS]):.1%}")
    for name in ("mean2","black"):
        D,t=per("choose","plain",name,"climb"); print(f"DECISION choosing days, unaltered, climb, {name:6s} {M.show(t)} | low "+" ".join(f"{v[4:]}:{a:.0f}" for v,a in zip(D,t[:,0]) if a<80),flush=True)
    T={}
    for mode in ("plain","gain","both"):
        for name in ("mean2","black"):
            for how in ("climb","search 4 + climb"):
                D,t=per("all",mode,name,how); T[name,how,mode]=t; V=list(D); sc=np.isin(V,S.SCORE); num=np.array([int(v[4:]) for v in V])
                print(f"{name:6s} {how:17s} {mode:6s} all 40 {M.show(t)} | scoring 15 {t[sc,0].mean():.1f} | 1-13 {t[num<=13,0].mean():.1f} | 14-40 {t[num>=14,0].mean():.1f}",flush=True)
    def d(a,b,m):
        x=(T[a]-T[b])[m,0]; q=np.percentile(x[rng.integers(len(x),size=(20000,len(x)))].mean(1),[2.5,97.5]); return f"{x.mean():+.1f} ({q[0]:+.1f} to {q[1]:+.1f}), images {(T[a]-T[b])[m,1].mean():+.1f}, better on {(x>0).sum()}, worse on {(x<0).sum()}"
    al=np.ones(40,bool)
    for g,m in (("all 40",al),("scoring 15",sc),("1-13",num<=13),("14-40",num>=14)): print(f"black minus mean2, search 4 + climb, unaltered [{g}]: {d(('black','search 4 + climb','plain'),('mean2','search 4 + climb','plain'),m)}")
    print("black, search 4 + climb, offset images minus unaltered:",d(("black","search 4 + climb","both"),("black","search 4 + climb","plain"),al))
    A=json.load(open("outputs/claude_agents/inner_starts.json"))["arms"]; t=T["black","search 4 + climb","plain"]
    for k,b in (("known corrected stop50","current search, trained, out"),("known raw stop50","current search, trained, in"),("rl published","RL as published"),("rl recorded corrected","RL retrained, out")):
        r=np.array([A[k]["inner"]["per"][v] for v in V])
        for g,m in (("all 40",al),("scoring 15",sc)):
            x=t[m,0]-r[m,0]; q=np.percentile(x[rng.integers(len(x),size=(20000,len(x)))].mean(1),[2.5,97.5]); print(f"black winner minus {b} [{g}]: {x.mean():+.1f} ({q[0]:+.1f} to {q[1]:+.1f}), images {(t[m,1]-r[m,1]).mean():+.1f}, better on {(x>0).sum()}, worse on {(x<0).sum()}")
    print("per sample, black / mean2:"," ".join(f"{v[4:]}:{a:.0f}/{b:.0f}" for v,a,b in zip(V,t[:,0],T['mean2','search 4 + climb','plain'][:,0])))
    json.dump({" | ".join(k):{v:x[i].tolist() for i,v in enumerate(V)} for k,x in T.items()},open("outputs/model_search/round5_scores.json","w"),indent=1)
