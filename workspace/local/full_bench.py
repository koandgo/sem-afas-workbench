"""The frozen learned-prior search (and the plain GP search) on every benchmark start. Resumable per sample."""
import sys; sys.path[:0]=[".","scripts","local"]
import json,pickle,time,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from baselines import guided_search as G, landscape_bo as L
from baselines.episode import all_starts
P={k:tuple(v) if isinstance(v,list) else v for k,v in json.load(open('outputs/claude_agents/final.json')).items()}
OUT=Path('outputs/baselines/landscape_bo'); OUT.mkdir(parents=True,exist_ok=True)
def one(a):
    v,at=a; r=L.Run(v,at,50,{**P,'images':48,'stop':.98})
    g=G.finish(G.Run(v,at,50,dict(measure='lmin',noise=.02,ucb=1.0,images=24),np.random.default_rng(1)),None)
    f=lambda r:(r.outcome,r.steps,[(n,[int(x) for x in q],bool(i),float(p)) for n,q,i,p in r.trace])
    return at,f(r),f(g)
if __name__=="__main__":
    t=time.time(); d=G.difficulty(); vs=sorted(d,key=lambda v:(G.fold_of(v),v))
    with ProcessPoolExecutor(6) as pool:
        for v in vs:
            p=OUT/f'{v}.pkl'
            if p.is_file(): continue
            S=[(v,tuple(int(x) for x in at)) for at in all_starts(G.table(v))]; rows=list(pool.map(one,S,chunksize=8)); pickle.dump(dict(v=v,c=[int(x) for x in G.center(v)],rows=rows),open(p,'wb'))
            ok=np.mean([r[1][0]=='success' for r in rows]); print(v,len(rows),f'{100*ok:.1f}% (RL at 50: {100*np.mean([np.mean([q[0] for q in G.rl_results(50)[s]]) for s in S]):.1f}%)',round((time.time()-t)/60),'min',flush=True)
