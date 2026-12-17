"""Shared pieces of the tuning runs: fixed starts, a results cache, scoring, and cross-validated choice."""
import sys,json,os; sys.path[:0]=[".","scripts","local"]
import numpy as np
from pathlib import Path
from baselines import guided_search as G, fast_search as F
CACHE=Path('outputs/claude_agents/tuning.jsonl'); PRICE=0.01  # one image is worth one point of success
def starts(n=16,seed=1):
    """n starts for each of the 40 samples, spread over easy to hard, in random order within the sample."""
    s=G.stratified_sets(n,seed); rng=np.random.default_rng(seed); by={}
    for v,a in s['tune']+s['test']: by.setdefault(v,[]).append(tuple(int(i) for i in a))
    return {v:[by[v][i] for i in rng.permutation(n)] for v in sorted(by)}
ST=starts(); VS=list(ST); FOLD=np.array([G.fold_of(v) for v in VS])
RUNG={'A':(0,4),'B':(4,16)}
RL=G.rl_results(25); RLS=np.array([np.mean([[q[0] for q in RL[v,a]] for a in ST[v]]) for v in VS]); RLN=np.array([np.mean([[q[1] for q in RL[v,a]] for a in ST[v]]) for v in VS])
key=lambda q:json.dumps(q,sort_keys=True,default=list)
_c={}
def _load():
    if not _c and CACHE.is_file():
        for l in CACHE.open(): r=json.loads(l); _c[r['cfg'],r['rung']]=r
    return _c
def run(q,rung,batch=12):
    """Per-sample arrays of (right, images, left area) for a configuration on one rung; cached."""
    c=_load(); k=(key(q),rung)
    if k not in c:
        a,b=RUNG[rung]; S=[(v,s) for v in VS for s in ST[v][a:b]]; R=F.play(S,q,batch=batch); n=b-a
        r=dict(cfg=k[0],rung=rung,ok=[int(x[0]) for x in R],n=[x[1] for x in R],left=[int(x[2]=='left_area') for x in R])
        if not q.get('sides') and not q.get('rivals') and q.get('stop',.8)>1: r['trace']=[[(round(s[2],3),int(s[3]),int(tuple(s[1])==tuple(int(i) for i in G.center(v)))) for s in x[4] if len(s)==4] for (v,_),x in zip(S,R)]
        with CACHE.open('a') as f: f.write(json.dumps(r)+'\n')
        c[k]=r
    return c[k]
def early(r,tau,first=4):
    """Re-score a run made without early stopping as if it had stopped at certainty tau."""
    ok,n=[],[]
    for t,o,m in zip(r['trace'],r['ok'],r['n']):
        i=next((i for i,(p,im,right) in enumerate(t) if i+1>=first and im and p>=tau),None); ok.append(o if i is None else t[i][2]); n.append(m if i is None else i+1)
    return dict(r,ok=ok,n=n)
def table(rs):
    """(40, 2) array: success and images per sample, pooled over rungs."""
    return np.concatenate([np.stack([np.array(r['ok'],float).reshape(len(VS),-1),np.array(r['n'],float).reshape(len(VS),-1)],-1) for r in rs],1).mean(1)
def ci(d,n=5000): b=d[np.random.default_rng(0).integers(len(d),size=(n,len(d)))].mean(1); return np.percentile(b,[2.5,97.5])
def line(name,t,base=None):
    d=t[:,0]-RLS; lo,hi=ci(d); s=f"{name:34s} {100*t[:,0].mean():5.1f}% in {t[:,1].mean():4.1f} | vs RL {100*d.mean():+5.1f} ({100*lo:+.0f} to {100*hi:+.0f})"
    if base is not None: e=(t[:,0]-PRICE*t[:,1])-(base[:,0]-PRICE*base[:,1]); lo,hi=ci(e); s+=f" | net vs current {100*e.mean():+.1f} ({100*lo:+.1f} to {100*hi:+.1f})"
    return s
def nested(tables):
    """Choose by training samples only, score on the held-out fold. tables: {name: (40,2)}."""
    names=list(tables); A=np.stack([tables[k] for k in names]); net=A[...,0]-PRICE*A[...,1]; out=np.zeros((len(VS),2)); chosen=[]
    for f in range(5): i=int(net[:,FOLD!=f].mean(1).argmax()); chosen.append(names[i]); out[FOLD==f]=A[i][FOLD==f]
    return out,chosen,float(np.mean([net[names.index(c)][FOLD!=f].mean() for f,c in enumerate(chosen)])-np.mean([net[names.index(c)][FOLD==f].mean() for f,c in enumerate(chosen)]))
