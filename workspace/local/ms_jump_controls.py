"""Is the jump useful, or does staying near the start do the work? Same starts, same finish, different jumps."""
import sys; sys.path[:0]=[".","local"]
from pathlib import Path
import numpy as np, ms_signals as S, ms_jump as J
from ms_search import table,starts
rng=np.random.default_rng(0); D=starts("all",999); REF=dict(zip(D,table("outputs/two_settings/known_corrected.jsonl","all",999)))
out={}; split={}
for d in J.NAMES:
    p=Path(f"outputs/xgboost_test/preds_{d}.npz")
    if not p.is_file() or d in ("04-03","08-27","10-29"): continue
    z=np.load(p); U=z["hgb|clean"]; s=z["starts"].astype(int); V=z["vols"]
    arms={"learned jump":U,"no jump, climb from the start":np.zeros_like(U)+1e-9*s,"jump of another start of the sample":U[np.concatenate([rng.permutation(np.flatnonzero(V==v)) for v in dict.fromkeys(V)])],"half the jump":U/2,"perfect jump (ceiling)":s.astype(float)}
    for a,u in arms.items():
        for v in dict.fromkeys(V):
            f=J.score(v,"lmin2_mean"); c=(np.array(f.shape)-1)//2; out.setdefault(a,{})[v]=np.mean([J.episode(f,c,q,w,"leaning") for q,w in zip(s[V==v],u[V==v])],0)*(100,1,100,100)
    for v in dict.fromkeys(V): split[v]=np.abs(s[V==v]).max(1)
vs=list(split); show=lambda t:f"{t[:,0].mean():5.1f} ± {t[:,0].std(ddof=1):4.1f}% in {t[:,1].mean():4.1f} ± {t[:,1].std(ddof=1):.1f}"
print(len(vs),"choosing-day samples, brightness out"); r=np.array([REF[v] for v in vs]); print(f"{'reference search':38s} {show(r)}")
for a,t in out.items(): t=np.array([t[v] for v in vs]); print(f"{a:38s} {show(t)} | searches with a refused request {t[:,2].mean():.0f}%")
print("start distance (largest knob), share of starts:",np.round(np.bincount(np.concatenate(list(split.values())))/sum(map(len,split.values())),2))
print("sample: learned jump / no jump / reference"); print({v[4:]:tuple(round(float(x)) for x in (out['learned jump'][v][0],out['no jump, climb from the start'][v][0],REF[v][0])) for v in vs})
