"""How often does the RL agent look at a simulated (out-of-range) image? Replays every benchmark start, 25 images.
Mode 'open' is the benchmark as published; 'block' refuses moves past the recorded range (the move still costs a step)."""
import sys; sys.path[:0]=["."]
import json,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
from baselines import bench
def one(a):
    seed,fold,mode,cap=a
    import torch; torch.set_num_threads(1)
    from sem_fastgym.agent import algorithms,artifacts
    from sem_fastgym.agent.env_factory import EnvFactory
    from sem_fastgym.agent.evaluation import enumerate_starts
    B=bench.active(); run=next(p for p in sorted(B.rl_stage_dir(f'rl_plain47_s{seed}').glob(f'*fold{fold}*')) if p.is_dir())
    L=artifacts.load_run(run); env=EnvFactory.from_loaded_run(L).make_eval_env('val'); base=env.unwrapped; base.max_steps=cap
    if mode=='block': base.out_of_bounds='block'
    m=algorithms.load_model(L.config.algorithm,str(L.model_path),device='cpu'); ax=list(base._size or {}) if getattr(base,'_size',None) else None; out=[]
    for g,s in enumerate_starts(env):
        obs,info=env.reset(options=dict(grid_id=g,start=s)); sim=[]; n=0
        while True:
            act,_=m.predict(obs,deterministic=True); obs,_,term,trunc,info=env.step(int(np.asarray(act).reshape(-1)[0])); n+=1
            if not base._inside(): sim.append(n)
            if term or trunc: break
        out.append((g,[int(i) for i in s],'left' if info.get('left_area') else 'cut' if not term else 'ok' if info['distance']==0 else 'wrong',n,len(sim)))
    return a,out
if __name__=='__main__':
    cap=25; jobs=[(s,f,m,cap) for m in ('open','block') for s in range(3) for f in range(5)]; t=time.time(); R={}
    with ProcessPoolExecutor(6) as p:
        for (s,f,m,_),o in p.map(one,jobs): R.setdefault(m,[]).extend([[s,*r] for r in o]); print(m,s,f,len(o),round((time.time()-t)/60,1),'min',flush=True)
    json.dump(R,open('outputs/claude_agents/real_use_rl.json','w'))
    for m,r in R.items():
        by={}
        for s,g,st,o,n,k in r: by.setdefault(g,[]).append((o=='ok',n,k>0,k/n,(o=='ok') and k==0))
        A=np.array([np.mean(v,0) for v in by.values()]); print(m,'success %.1f in %.1f | searches that used a simulated image %.1f%% | share of images %.1f%% | right without any simulated image %.1f%%'%(100*A[:,0].mean(),A[:,1].mean(),100*A[:,2].mean(),100*A[:,3].mean(),100*A[:,4].mean()))
