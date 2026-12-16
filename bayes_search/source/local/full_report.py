"""Scores on every benchmark start: the new search, the simpler GP search and the RL agent. Mean over samples, as the benchmark does."""
import sys,json,pickle,glob; sys.path[:0]=[".","scripts","local"]
import numpy as np
from baselines import guided_search as G
S=json.load(open('outputs/claude_agents/sets.json')); test={v for v,_ in S['test']}; D=[pickle.load(open(p,'rb')) for p in sorted(glob.glob('outputs/baselines/landscape_bo/vol_*.pkl'))]; rng=np.random.default_rng(0)
def play(run,c,tau,cap):
    out,steps,tr=run
    for n,q,im,p in tr:
        if n>=6 and im and p>=tau or n>=cap-1: return q==c,n
    return out=='success',steps
res={}; print(len(D),'samples',sum(len(d['rows']) for d in D),'starts')
for cap in (25,50):
    R=G.rl_results(cap); rl={d['v']:np.mean([[np.mean([q[j] for q in R[d['v'],tuple(r[0])]]) for j in (0,1)] for r in d['rows']],0) for d in D}
    for name,col,tau in (('new_80',1,.8),('new_90',1,.9),('new_98',1,.98),('gp',2,8)):
        if name=='gp' and cap==50: continue
        x={d['v']:np.mean([play(r[col],d['c'],tau,cap) for r in d['rows']],0) for d in D}
        for part,vs in (('all',list(x)),('never tuned on',[v for v in x if v in test])):
            a,b=np.array([x[v] for v in vs]),np.array([rl[v] for v in vs]); g=a[:,0]-b[:,0]; bs=g[rng.integers(len(g),size=(10000,len(g)))].mean(1); k=f'{name} cap{cap} {part}'
            res[k]=dict(success=a[:,0].mean(),images=a[:,1].mean(),rl=b[:,0].mean(),rl_images=b[:,1].mean(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),samples=len(vs),better=int((g>0).sum()))
            r=res[k]; print(f"{k:28s} {100*r['success']:.1f}% in {r['images']:.1f} | RL {100*r['rl']:.1f}% in {r['rl_images']:.1f} | {100*g.mean():+.1f} ({100*r['lo']:+.0f} to {100*r['hi']:+.0f}) better on {r['better']}/{len(vs)} samples")
        if name=='new_80': res[f'per sample cap{cap}']={v:[float(x[v][0]),float(x[v][1]),float(rl[v][0])] for v in x}
g={}
for cap,d in ((25,'methods_b25'),(50,'methods')):
    vals=[v for f in range(5) for v in json.load(open(f'outputs/baselines/{d}/guided_bo/fold{f}/budget_curve.json'))[str(cap)]['per_grid_success'].values()]; g[cap]=float(np.mean(vals)); print('official guided_bo cap',cap,len(vals),'samples',round(100*g[cap],1))
res['guided_bo']=g; json.dump(res,open('outputs/claude_agents/full_report.json','w'),indent=1,default=float)
