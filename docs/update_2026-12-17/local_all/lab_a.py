import sys,time; sys.path[:0]=[".","scripts"]
import numpy as np, json
from concurrent.futures import ProcessPoolExecutor
from baselines import guided_search as G, agent_net, agentic_bo, episode
import torch; torch.set_num_threads(1)
def one(a):
    v,at,mode=a
    f=G.fold_of(v); nets=dict(g=agent_net.NetGrader(f,v),a=agent_net.NetAdvisor(f,v))
    def ans(run,kind,*q): return nets['g'].compare(*q) if kind=='grade' else nets['a'].belief(q[0])
    r=G.finish(G.Run(v,at,50,dict(images=48),np.random.default_rng(1),grade='g' in mode,advise='a' in mode),ans)
    return v,at,mode,r.outcome,r.steps,[(n,*[int(x) for x in np.subtract(q,r.c)],s,k) for n,q,s,k in r.trace]
if __name__=="__main__":
    S=G.stratified_sets(12); d=G.difficulty()
    for h in S:
        vs=sorted({v for v,_ in S[h]},key=d.get); print(h,len(S[h]),'mean RL@25 of samples',round(np.mean([d[v] for v in vs]),3),[f"{v[4:]}:{100*d[v]:.0f}" for v in vs])
        for cap in (25,50):
            R=G.rl_results(cap); x=np.array([[np.mean([r[0] for r in R[k]]),np.mean([r[1] for r in R[k]])] for k in S[h]]); print('  RL on these starts, cap',cap,'success',x[:,0].mean().round(3),'steps',x[:,1].mean().round(1))
    json.dump(S,open('outputs/claude_agents/sets.json','w'),default=int)
    # same as agentic_bo?
    v,at=S['tune'][5]; r=G.finish(G.Run(v,at,25,dict(images=24),np.random.default_rng(1)),None); q=episode.run_episode(agentic_bo.agentic_bo,{**G.SETTINGS,'images':24},v,G.table(v),at,25,np.random.default_rng(1)); print('parity',r.outcome,r.final,r.steps,'|',q.outcome,q.final,q.frames)
    t=time.time()
    with ProcessPoolExecutor(3) as pool: out=list(pool.map(one,[(v,at,m) for m in ('','ga','g','a') for v,at in S['tune']],chunksize=10))
    json.dump(out,open('outputs/claude_agents/lab_a.json','w'),default=int); print(round(time.time()-t),'s')
    for m in ('','g','a','ga'):
        rs=[o for o in out if o[2]==m]
        def at_cap(o,n):  # answer had it stopped at n images
            for x in o[5]:
                if x[0]==n: return x[1:4]==(0,0,0) or list(x[1:4])==[0,0,0]
            return False
        print(m or 'plain',{n:round(np.mean([at_cap(o,n) for o in rs]),3) for n in (12,16,20,24,32,40,48)},'left',np.mean([o[3]=='left_area' for o in rs]).round(3))
