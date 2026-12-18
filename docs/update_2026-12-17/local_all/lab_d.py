import sys,time; sys.path[:0]=[".","scripts"]
import numpy as np, json, itertools
from concurrent.futures import ProcessPoolExecutor
from baselines import guided_search as G, agent_net
import torch; torch.set_num_threads(1)
C={}
for m,noise,ucb in itertools.product(('lmin','ptot'),(.02,.1),(1.0,2.0)): C[f'{m} n{noise} u{ucb}']=dict(measure=m,noise=noise,ucb=ucb,mode='')
for noise,ucb in itertools.product((.02,.1),(1.0,2.0)): C[f'lmin n{noise} u{ucb} +advisor']=dict(measure='lmin',noise=noise,ucb=ucb,mode='a')
C['lmin n0.1 u2.0 +both']=dict(measure='lmin',noise=.1,ucb=2.0,mode='ga')
def one(a):
    v,at,k=a; c=dict(C[k]); mode=c.pop('mode'); f=G.fold_of(v); g,ad=agent_net.NetGrader(f,v),agent_net.NetAdvisor(f,v)
    ans=lambda run,kind,*q: g.compare(*q) if kind=='grade' else ad.belief(q[0])
    r=G.finish(G.Run(v,at,50,dict(images=40,**c),np.random.default_rng(1),grade='g' in mode,advise='a' in mode),ans)
    return v,at,k,r.outcome,r.steps,[(n,*[int(x) for x in np.subtract(q,r.c)],s,u) for n,q,s,u in r.trace]
if __name__=="__main__":
    S=json.load(open('outputs/claude_agents/sets.json')); t=time.time()
    with ProcessPoolExecutor(4) as pool: out=list(pool.map(one,[(v,tuple(at),m) for m in C for v,at in S['tune']],chunksize=20))
    json.dump(out,open('outputs/claude_agents/lab_d.json','w'),default=int); print(round(time.time()-t),'s')
    N=(8,12,16,20,24,32,40); print(' '*28,*N)
    for m in C:
        rs=[o for o in out if o[2]==m]; at=lambda o,n: any(x[0]==n and list(x[1:4])==[0,0,0] for x in o[5])
        print(f'{m:28s}',*[f"{100*np.mean([at(o,n) for o in rs]):5.1f}" for n in N],' left area',round(100*np.mean([o[3]=='left_area' for o in rs]),1))
