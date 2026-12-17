import sys,json; sys.path[:0]=[".","local"]
import numpy as np
from ms_finish import *; from ms_search import starts,table
D=starts("choose",999); A=json.load(open("outputs/claude_agents/inner_starts.json"))["arms"]; get=lambda k:np.array([A[k]["inner"]["per"][v] for v in D]); rng=np.random.default_rng(0)
s2=lambda t:f"{t[:,0].mean():5.1f} ± {t[:,0].std(ddof=1):4.1f}% in {t[:,1].mean():4.1f} ± {t[:,1].std(ddof=1):3.1f}"
print(sum(map(len,D.values())),"starts, choosing days")
for k in ("known corrected stop50","new corrected stop50","known raw stop50","new raw stop50","rl published","rl recorded raw","rl recorded corrected"): print(f"{k:40s} {s2(get(k))}")
T={}
for nm,label in (("lmin2_mean","out"),("lmin2","IN")):
    for o in ("fixed","slope"): T[nm,o]=per(D,lambda v,k,a:from_start(v,a,nm,order=o)); print(f"{'climb '+o+', brightness '+label:40s} {show(T[nm,o])}")
t=T["lmin2_mean","slope"]
for k in ("known corrected stop50","new corrected stop50","rl published"): d=t[:,0]-get(k)[:,0]; b=np.percentile(d[rng.integers(len(d),size=(10000,len(d)))].mean(1),[2.5,97.5]); print(f"climb slope (out) minus {k}: {d.mean():+.1f} ({b[0]:+.1f} to {b[1]:+.1f})")
print("per sample: climb out / climb in / RL published"); print({v[4:]:(round(x),round(y),round(z)) for v,x,y,z in zip(D,t[:,0],T["lmin2","slope"][:,0],get("rl published")[:,0])})
# where do the failures end?
from collections import Counter
for v in D:
    i=list(D).index(v)
    if t[i,0]<90:
        c=Counter()
        for o,a in D[v]:
            sc=Scope(v,"lmin2_mean",a); sc.look(a); e=climb(sc,a); c[tuple(int(p-q) for p,q in zip(e,sc.best))]+=1
        print(v,"ends (offset from best):",c.most_common(5))
