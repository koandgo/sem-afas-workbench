"""Frozen settings on the untouched test half, against the RL agent on the same starts."""
import sys; sys.path[:0]=[".","scripts","local"]
import json,pickle,numpy as np,time
from concurrent.futures import ProcessPoolExecutor
from baselines import guided_search as G, landscape_bo as L, agent_net
P={k:tuple(v) if isinstance(v,list) else v for k,v in json.load(open('outputs/claude_agents/final.json')).items()}
def one(a):
    v,at,kind=a
    if kind=='landscape':
        r=L.Run(v,at,50,{**P,'images':48,'stop':1.1}); return dict(v=v,at=at,kind=kind,outcome=r.outcome,steps=r.steps,c=r.c,trace=r.trace)
    par=dict(measure='lmin',noise=.02,ucb=1.0,images=48) if kind=='gp' else dict(measure='tenengrad',noise=.1,ucb=2.0,images=48)
    r=G.finish(G.Run(v,at,50,par,np.random.default_rng(1)),None); return dict(v=v,at=at,kind=kind,outcome=r.outcome,steps=r.steps,c=r.c,trace=r.trace)
def play(o,tau,cap):
    """Outcome when it may take at most cap-1 images and stops at certainty tau (or answer unchanged tau times for the GP)."""
    for n,q,im,p in o['trace']:
        if n>=6 and im and p>=tau or n>=cap-1: return q==o['c'],n
    return o['outcome']=='success',o['steps']
if __name__=="__main__":
    half=sys.argv[1]; S=sorted(json.load(open('outputs/claude_agents/sets.json'))[half],key=lambda s:G.fold_of(s[0])); t=time.time()
    with ProcessPoolExecutor(6) as pool: out=list(pool.map(one,[(v,tuple(at),k) for k in ('landscape','gp','gp-teng') for v,at in S],chunksize=12))
    pickle.dump(out,open(f'outputs/claude_agents/{half}_runs.pkl','wb')); print(round(time.time()-t),'s')
